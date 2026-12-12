import asyncio
import json
from decimal import Decimal

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from travel_policy_agent.agent import AgentSession
from travel_policy_agent.agent_models import (
    AgentError,
    FinishAction,
    ModelContext,
    ToolAction,
    ToolObservation,
    TransientModelError,
    TripDraft,
    UserMessage,
)
from travel_policy_agent.azure_model import (
    AzureChatModel,
    AzureSettings,
    CostLimits,
    prompt_versions,
)
from travel_policy_agent.evaluation import EvaluationDataset, evaluate_dataset, load_dataset, main
from travel_policy_agent.fixtures import load_demo
from travel_policy_agent.guidance_demo import POLICY_QUERY
from travel_policy_agent.knowledge import PolicyKnowledge, document_from_policy
from travel_policy_agent.models import PolicyReference
from travel_policy_agent.tools import tool_schemas

URL = (
    "https://example.openai.azure.com/openai/deployments/test-model/"
    "chat/completions?api-version=2025-04-01-preview"
)
KEY = "fake-key-for-mock-tests"


def settings(**updates: object) -> AzureSettings:
    return AzureSettings.model_validate(
        {"chat_completions_url": SecretStr(URL), "api_key": SecretStr(KEY), **updates}
    )


def limits(**updates: object) -> CostLimits:
    return CostLimits.model_validate(
        {
            "max_requests": 100,
            "max_cost_usd": Decimal("10"),
            "input_usd_per_million": Decimal("1"),
            "output_usd_per_million": Decimal("2"),
            **updates,
        }
    )


def context(*, observations: tuple[ToolObservation, ...] = ()) -> ModelContext:
    bundle = load_demo()
    return ModelContext(
        messages=(UserMessage(text="Beijing to Shanghai Jan 12-14, 2027, with hotel."),),
        draft=TripDraft(),
        request=bundle.demo.request,
        as_of=bundle.demo.as_of,
        observations=observations,
        tool_schemas_json=json.dumps(tool_schemas(include_policy=True)),
    )


def response(
    content: str | None = None,
    *,
    calls: list[dict[str, object]] | None = None,
    reason: str | None = None,
    refusal: str | None = None,
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "mock-deployment-version",
            "choices": [
                {
                    "finish_reason": reason or ("tool_calls" if calls is not None else "stop"),
                    "message": {"content": content, "tool_calls": calls or [], "refusal": refusal},
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        },
    )


def native(name: str, arguments: object, call_id: str = "call-1") -> dict[str, object]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def mocked(reply: httpx.Response, **budget: object) -> AzureChatModel:
    return AzureChatModel(
        settings(), limits(**budget), transport=httpx.MockTransport(lambda _: reply)
    )


def test_live_requires_opt_in_and_secrets_are_redacted() -> None:
    with pytest.raises(AgentError, match="explicit authorization"):
        AzureChatModel(settings(), limits())
    assert KEY not in repr(settings())
    assert URL not in repr(settings())
    with pytest.raises(AgentError, match="redacted") as error:
        AzureSettings.from_env({"AZURE_OPENAI_API_KEY": KEY})
    assert KEY not in str(error.value)


def test_non_mock_transport_cannot_bypass_live_gate() -> None:
    with pytest.raises(AgentError) as error:
        AzureChatModel(settings(), limits(), transport=httpx.AsyncHTTPTransport())
    assert error.value.code == "INVALID_TRANSPORT"


def test_cancellation_is_recorded_and_reservation_is_retained() -> None:
    async def handle(request: httpx.Request) -> httpx.Response:
        raise asyncio.CancelledError

    model = AzureChatModel(settings(), limits(), transport=httpx.MockTransport(handle))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(model.extract(context()))
    assert model.records[0].outcome == "CANCELLED"
    assert model.records[0].input_tokens is None
    assert model.accounted_cost_usd > 0


@pytest.mark.parametrize(
    "url",
    [
        URL.replace("https://", "http://"),
        URL.replace("example.openai.azure.com", "example.openai.azure.com.evil.invalid"),
        URL.replace("/chat/completions", "/responses"),
        URL + "&api-version=2025-04-01-preview",
        URL + "&extra=secret",
        URL + "#fragment",
        URL.replace("https://", "https://user:password@"),
        URL.replace("example.openai.azure.com", "example.openai.azure.com:444"),
    ],
)
def test_endpoint_validation(url: str) -> None:
    with pytest.raises(ValidationError):
        settings(chat_completions_url=SecretStr(url))


def test_extraction_patch_payload_and_usage() -> None:
    captured: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return response('{"return_date":"2027-01-14","needs_hotel":true}')

    model = AzureChatModel(settings(), limits(), transport=httpx.MockTransport(handle))
    patch = json.loads(asyncio.run(model.extract(context())))
    assert patch == {"return_date": "2027-01-14", "needs_hotel": True}
    payload = json.loads(captured[0].content)
    assert captured[0].headers["api-key"] == KEY
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["messages"][-1]["content"] == context().messages[-1].text
    assert payload["max_completion_tokens"] == 1500
    assert "temperature" not in payload
    assert "tools" not in payload
    record = model.records[0]
    assert record.outcome == "ok"
    assert record.provider_model == "mock-deployment-version"
    assert record.input_tokens == 100 and record.output_tokens == 20
    assert record.estimated_cost_usd == Decimal("0.00014")
    assert model.accounted_cost_usd == Decimal("0.00014")
    assert record.prompt_sha256 == prompt_versions()["extract-v1"]
    assert KEY not in record.model_dump_json() and URL not in record.model_dump_json()


def test_native_calls_and_tool_transcript() -> None:
    observation = ToolObservation(
        call_id="old",
        name="retrieve_policy",
        scope="policy",
        arguments={"query": POLICY_QUERY},
        retrieval_status="unavailable",
    )

    def handle(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        names = {item["function"]["name"] for item in payload["tools"]}
        assert names == {"search_flights", "search_hotels", "retrieve_policy", "finish"}
        assert payload["tool_choice"] == "required"
        assistant, tool = payload["messages"][-2:]
        assert assistant["tool_calls"][0]["id"] == tool["tool_call_id"] == "old"
        assert (
            json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == observation.arguments
        )
        assert json.loads(tool["content"])["retrieval_status"] == "unavailable"
        return response(calls=[native("retrieve_policy", {"query": POLICY_QUERY})])

    model = AzureChatModel(settings(), limits(), transport=httpx.MockTransport(handle))
    action = ToolAction.model_validate_json(
        asyncio.run(model.decide(context(observations=(observation,))))
    )
    assert action.calls[0].name == "retrieve_policy"
    assert action.calls[0].arguments == {"query": POLICY_QUERY}


def test_native_finish() -> None:
    model = mocked(response(calls=[native("finish", {"kind": "finish", "candidates": []})]))
    assert FinishAction.model_validate_json(asyncio.run(model.decide(context()))).candidates == ()


@pytest.mark.parametrize(
    ("reply", "phase", "code"),
    [
        (response("not-json"), "extract", "PROVIDER_SCHEMA"),
        (response('{"needs_hotel":"yes"}'), "extract", "PROVIDER_SCHEMA"),
        (response('{"employee_grade":"executive"}'), "extract", "PROVIDER_SCHEMA"),
        (response("{}", reason="length"), "extract", "PROVIDER_INCOMPLETE"),
        (response("{}", reason="content_filter"), "extract", "PROVIDER_INCOMPLETE"),
        (response(refusal="No"), "extract", "PROVIDER_REFUSAL"),
        (response('{"kind":"finish","candidates":[]}'), "decide", "PROVIDER_SCHEMA"),
        (
            response(
                calls=[
                    native("finish", {"kind": "finish", "candidates": []}),
                    native("retrieve_policy", {"query": POLICY_QUERY}, "call-2"),
                ]
            ),
            "decide",
            "MIXED_FINISH",
        ),
        (httpx.Response(200, json={"choices": []}), "extract", "PROVIDER_SCHEMA"),
        (httpx.Response(401, text=KEY + URL), "extract", "HTTP_401"),
        (httpx.Response(400, text=KEY + URL), "extract", "HTTP_400"),
        (
            httpx.Response(302, headers={"location": "https://example.invalid"}),
            "extract",
            "HTTP_302",
        ),
    ],
)
def test_failures_are_explicit_redacted_and_not_retried(
    reply: httpx.Response, phase: str, code: str
) -> None:
    model = mocked(reply)
    with pytest.raises(AgentError) as error:
        asyncio.run(model.extract(context()) if phase == "extract" else model.decide(context()))
    assert error.value.code == code
    assert KEY not in str(error.value) and URL not in str(error.value)
    assert model.requests == 1
    assert model.records[0].outcome == code


@pytest.mark.parametrize("status", [429, 500, 503])
def test_transient_http_retains_unknown_usage_reservation(status: int) -> None:
    model = mocked(httpx.Response(status, text=KEY + URL))
    with pytest.raises(TransientModelError):
        asyncio.run(model.extract(context()))
    assert model.records[0].outcome == f"HTTP_{status}"
    assert model.records[0].input_tokens is None
    assert model.accounted_cost_usd > 0


@pytest.mark.parametrize("error_type", [httpx.ReadTimeout, httpx.ConnectError])
def test_transport_errors_redact_details(error_type: type[httpx.TransportError]) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        raise error_type(KEY + URL, request=request)

    model = AzureChatModel(settings(), limits(), transport=httpx.MockTransport(handle))
    with pytest.raises(TransientModelError) as error:
        asyncio.run(model.extract(context()))
    assert KEY not in str(error.value) and URL not in str(error.value)
    assert len(model.records) == 1


def test_request_and_cost_limits_block_before_transport() -> None:
    model = mocked(response("{}"), max_requests=1)
    asyncio.run(model.extract(context()))
    with pytest.raises(AgentError) as error:
        asyncio.run(model.extract(context()))
    assert error.value.code == "REQUEST_BUDGET"
    assert len(model.records) == 1
    model = mocked(response("{}"), max_cost_usd=Decimal("0.000001"))
    with pytest.raises(AgentError) as error:
        asyncio.run(model.extract(context()))
    assert error.value.code == "COST_BUDGET"
    assert model.requests == 0 and model.records == []


def test_context_byte_limit_blocks_before_transport() -> None:
    model = AzureChatModel(
        settings(max_input_bytes=1000),
        limits(),
        transport=httpx.MockTransport(lambda _: pytest.fail("Unexpected transport request")),
    )
    with pytest.raises(AgentError) as error:
        asyncio.run(model.decide(context()))
    assert error.value.code == "CONTEXT_BUDGET"
    assert model.requests == 0


def test_budget_accounts_for_actual_usage_above_reservation() -> None:
    reply = response("{}").json()
    reply["usage"]["prompt_tokens"] = 1_000_000
    model = mocked(httpx.Response(200, json=reply), max_cost_usd=Decimal("0.1"))
    with pytest.raises(AgentError) as error:
        asyncio.run(model.extract(context()))
    assert error.value.code == "COST_BUDGET"
    assert model.accounted_cost_usd > Decimal("1")
    assert model.records[0].input_tokens == 1_000_000


def test_agent_integration_native_calls_finish_and_retry() -> None:
    bundle = load_demo()
    document = document_from_policy(bundle.policy)
    from travel_policy_agent.agent_demo import search_action

    queries = json.loads(search_action(bundle.demo.request))["calls"]
    native_queries = [native(call["name"], call["arguments"], call["call_id"]) for call in queries]
    native_queries.append(native("retrieve_policy", {"query": POLICY_QUERY}, "policy"))
    finish = {
        "kind": "finish",
        "candidates": [bundle.demo.selection.model_dump(mode="json", exclude={"policy"})],
        "citations": [
            {
                "policy_id": clause.policy_id,
                "version": clause.version,
                "clause_id": clause.clause_id,
            }
            for clause in document.clauses
        ],
    }
    replies = iter(
        [
            httpx.Response(429),
            response(bundle.demo.request.model_dump_json()),
            response(calls=native_queries),
            response(calls=[native("finish", finish)]),
        ]
    )
    model = AzureChatModel(
        settings(), limits(), transport=httpx.MockTransport(lambda _: next(replies))
    )
    agent = AgentSession(
        model,
        bundle.catalog,
        PolicyReference(policy_id=bundle.policy.policy_id, version=bundle.policy.version),
        as_of=bundle.demo.as_of,
        knowledge=PolicyKnowledge(
            employee=bundle.demo.employee, rules=bundle.policy, documents=(document,)
        ),
    )
    result = asyncio.run(agent.advance(context().messages[-1].text))
    assert result.status == "AWAITING_SELECTION"
    assert result.mode == "azure_openai"
    assert result.usage.model_calls == 4
    assert result.candidates[0].total_cents == 250000
    assert len(model.records) == 4


def test_dataset_has_thirty_distinct_cases_and_frozen_splits() -> None:
    dataset = load_dataset()
    assert len(dataset.cases) == 30
    assert len({case.case_id for case in dataset.cases}) == 30
    assert sum(case.split == "dev" for case in dataset.cases) == 10
    assert sum(case.split == "holdout" for case in dataset.cases) == 20
    with pytest.raises(ValidationError, match="unique"):
        EvaluationDataset(
            version=dataset.version,
            expected_trip=dataset.expected_trip,
            cases=(dataset.cases[0], dataset.cases[0]),
        )


def test_all_offline_tasks_pass_without_model_quality_claims() -> None:
    report = asyncio.run(evaluate_dataset(load_dataset(), split="all"))
    assert report.case_count == report.passed == 30
    assert report.mode == "offline_fixture"
    assert report.fixture_match_rate == 1
    assert report.task_success_rate is None
    assert report.model_quality_evaluated is False
    assert report.provider_requests == 0
    assert report.estimated_known_cost_usd is None
    assert report.failure_counts == {}
    assert len(report.code_sha256) == len(report.dataset_sha256) == 64
    assert report.prompt_hashes == prompt_versions()
    clarification = next(case for case in report.cases if case.case_id == "dev-03")
    assert clarification.model_requests == 4


def test_oracle_does_not_drive_replay_and_failures_remain_in_denominator() -> None:
    dataset = load_dataset()
    changed = dataset.model_dump()
    changed["cases"] = (
        {**dataset.cases[0].model_dump(), "expected_statuses": ("NO_RESULTS",)},
        dataset.cases[1].model_dump(),
    )
    report = asyncio.run(evaluate_dataset(EvaluationDataset.model_validate(changed)))
    assert report.case_count == 2 and report.passed == 1
    assert report.fixture_match_rate == 0.5
    assert report.cases[0].actual_statuses == ("AWAITING_SELECTION",)
    assert report.failure_counts == {"status_mismatch": 1}


def test_mock_failures_are_not_real_quality_metrics_and_gold_is_not_sent() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        content = request.content.decode()
        for gold in ("expected_statuses", "AWAITING_SELECTION", "dev-01", "fixture", "split"):
            assert gold not in content
        return httpx.Response(401, text=KEY)

    model = AzureChatModel(settings(), limits(), transport=httpx.MockTransport(handle))
    report = asyncio.run(evaluate_dataset(load_dataset(), azure=model, limit=2))
    assert report.mode == "azure_mock"
    assert report.task_success_rate is None and not report.model_quality_evaluated
    assert report.case_count == 2 and report.passed == 0
    assert report.provider_requests == report.unknown_usage_requests == 2
    assert report.failure_counts["HTTP_401"] == 2
    assert KEY not in report.model_dump_json() and URL not in report.model_dump_json()


@pytest.mark.parametrize(
    "arguments",
    [
        ["--mode", "azure_openai"],
        ["--mode", "azure_openai", "--allow-live"],
        ["--allow-live"],
        ["--limit", "0"],
        ["--max-cost-usd", "not-a-number"],
    ],
)
def test_cli_rejects_incomplete_or_invalid_live_configuration(
    monkeypatch: pytest.MonkeyPatch, arguments: list[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["travel-agent-eval", *arguments])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
