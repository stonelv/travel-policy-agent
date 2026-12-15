import asyncio
import hashlib
import json
from datetime import datetime
from decimal import Decimal
from importlib.resources import files
from typing import Literal

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from travel_policy_agent.agent import AgentSession
from travel_policy_agent.agent_models import (
    AgentError,
    FinishAction,
    ModelContext,
    ToolAction,
    ToolCall,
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
from travel_policy_agent.evaluation import (
    EvaluationCase,
    EvaluationDataset,
    EvaluationReport,
    evaluate_dataset,
    load_dataset,
    main,
)
from travel_policy_agent.fixtures import load_demo
from travel_policy_agent.guidance_demo import POLICY_QUERY
from travel_policy_agent.knowledge import PolicyKnowledge, document_from_policy
from travel_policy_agent.model_runtime import CallRecord, prompt_text, schema_diagnostic
from travel_policy_agent.models import PolicyReference, TripRequest
from travel_policy_agent.tools import ReadOnlyTools, tool_schemas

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
    assert payload["messages"][0] == {"role": "system", "content": prompt_text("extract")}
    assert payload["max_completion_tokens"] == 1500
    assert "temperature" not in payload
    assert "tools" not in payload
    record = model.records[0]
    assert record.outcome == "ok"
    assert record.provider_model == "mock-deployment-version"
    assert record.input_tokens == 100 and record.output_tokens == 20
    assert record.estimated_cost_usd == Decimal("0.00014")
    assert model.accounted_cost_usd == Decimal("0.00014")
    assert record.prompt_version == "extract-v2"
    assert record.prompt_sha256 == prompt_versions()["extract-v2"]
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
    assert (model.records[0].schema_diagnostic is not None) == (code == "PROVIDER_SCHEMA")


@pytest.mark.parametrize(
    ("reply", "phase", "reason", "path", "error_type"),
    [
        (httpx.Response(200, text=KEY), "extract", "response_schema", (), "json_invalid"),
        (response("not-json"), "extract", "extraction_fields", (), "json_invalid"),
        (
            response('{"needs_hotel":"yes"}'),
            "extract",
            "extraction_fields",
            ("needs_hotel",),
            "bool_type",
        ),
        (
            response(calls=[native("finish", {"kind": "finish", "candidates": []})]),
            "extract",
            "extraction_shape",
            None,
            None,
        ),
        (
            response(KEY, calls=[native("finish", {"kind": "finish", "candidates": []})]),
            "decide",
            "decision_shape",
            None,
            None,
        ),
        (response(KEY), "decide", "decision_shape", None, None),
        (
            response(calls=[native("finish", {"kind": "finish"})]),
            "decide",
            "finish_arguments",
            ("candidates",),
            "missing",
        ),
        (
            response(calls=[native("finish", {"kind": "finish", "candidates": KEY})]),
            "decide",
            "finish_arguments",
            ("candidates",),
            "tuple_type",
        ),
        (
            response(
                calls=[
                    native(
                        "finish",
                        {"kind": "finish", "candidates": [], "citations": [{"policy_id": KEY}]},
                    )
                ]
            ),
            "decide",
            "finish_arguments",
            ("citations", 0, "version"),
            "missing",
        ),
        (
            response(calls=[native("retrieve_policy", [KEY])]),
            "decide",
            "tool_arguments",
            (),
            "dict_type",
        ),
    ],
)
def test_schema_failure_diagnostics(
    reply: httpx.Response,
    phase: str,
    reason: str,
    path: tuple[str | int, ...] | None,
    error_type: str | None,
) -> None:
    model = mocked(reply)
    with pytest.raises(AgentError) as error:
        asyncio.run(model.extract(context()) if phase == "extract" else model.decide(context()))
    assert error.value.code == "PROVIDER_SCHEMA"
    record = model.records[0]
    diagnostic = record.schema_diagnostic
    assert diagnostic is not None and diagnostic.reason == reason
    if path is not None:
        assert diagnostic.validation_errors[0].path == path
        assert diagnostic.validation_errors[0].error_type == error_type
        assert diagnostic.validation_error_count > 0
    else:
        assert diagnostic.validation_errors == ()
    if reason == "response_schema":
        assert diagnostic.response is None and record.input_tokens is None
        assert model.accounted_cost_usd > 0
    else:
        assert diagnostic.response is not None
        assert record.input_tokens == 100 and record.output_tokens == 20
        assert record.estimated_cost_usd == model.accounted_cost_usd == Decimal("0.00014")
    assert KEY not in record.model_dump_json() and URL not in record.model_dump_json()
    assert model.requests == len(model.records) == 1


def test_schema_diagnostics_bound_and_redact_unknown_field_names() -> None:
    extras = {f"{KEY}-{index}": URL for index in range(40)}
    model = mocked(
        response(calls=[native("finish", {"kind": "finish", "candidates": [], **extras})])
    )
    with pytest.raises(AgentError):
        asyncio.run(model.decide(context()))
    diagnostic = model.records[0].schema_diagnostic
    assert diagnostic is not None
    assert diagnostic.validation_error_count == 40
    assert len(diagnostic.validation_errors) == 8 and diagnostic.validation_errors_truncated
    assert all(issue.path == ("redacted",) for issue in diagnostic.validation_errors)
    assert all(issue.error_type == "extra_forbidden" for issue in diagnostic.validation_errors)
    assert KEY not in diagnostic.model_dump_json() and URL not in diagnostic.model_dump_json()


def test_response_summary_redacts_and_bounds_function_names() -> None:
    model = mocked(
        response(
            KEY,
            calls=[native(KEY, {"query": URL}, f"call-{n}") for n in range(12)],
            reason=URL,
        )
    )
    with pytest.raises(AgentError):
        asyncio.run(model.decide(context()))
    diagnostic = model.records[0].schema_diagnostic
    assert diagnostic is not None and diagnostic.reason == "decision_shape"
    summary = diagnostic.response
    assert summary is not None and summary.has_text and not summary.has_refusal
    assert summary.finish_reason == "other"
    assert summary.tool_call_count == 12
    assert summary.function_names == ("unknown",) * 8 and summary.function_names_truncated
    assert KEY not in diagnostic.model_dump_json() and URL not in diagnostic.model_dump_json()


def test_validation_diagnostics_redact_custom_errors_and_deep_paths() -> None:
    from pydantic_core import PydanticCustomError

    error = ValidationError.from_exception_data(
        "unsafe-response",
        [
            {
                "type": PydanticCustomError(KEY, URL, {"secret": KEY}),
                "loc": ("citations", 123456, KEY, *("candidates" for _ in range(20))),
                "input": {"secret": KEY},
            }
        ],
    )
    diagnostic = schema_diagnostic("finish_arguments", error)
    assert diagnostic.validation_errors_truncated
    issue = diagnostic.validation_errors[0]
    assert len(issue.path) == 12
    assert issue.path[:3] == ("citations", "redacted", "redacted")
    assert issue.error_type == "other"
    assert KEY not in diagnostic.model_dump_json() and URL not in diagnostic.model_dump_json()


def test_old_call_records_remain_readable_without_diagnostics() -> None:
    model = mocked(response("{}"))
    asyncio.run(model.extract(context()))
    payload = model.records[0].model_dump(exclude={"schema_diagnostic"})
    assert CallRecord.model_validate(payload).schema_diagnostic is None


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
    assert hashlib.sha256(dataset.model_dump_json().encode()).hexdigest() == (
        "3288e7ae14e474243753fb207ca418f6637f3f0011e83febfdec52fecde0665b"
    )
    with pytest.raises(ValidationError, match="unique"):
        EvaluationDataset(
            version=dataset.version,
            expected_trip=dataset.expected_trip,
            cases=(dataset.cases[0], dataset.cases[0]),
        )


def test_prompt_versions_preserve_history_and_use_v2_extraction() -> None:
    versions = prompt_versions()
    assert set(versions) == {"extract-v2", "decide-v1"}
    assert versions["decide-v1"] == (
        "d46ae4eb765bc76b62fdf737381649a20a1eec00ebeebda89cfbe031bd44b204"
    )
    old = files("travel_policy_agent").joinpath("prompts/extract-v1.txt").read_bytes()
    assert hashlib.sha256(old).hexdigest() == (
        "dd1a7a54ce2a66398f4aedccd4d184a6110e574099c87dcea56d68af49d7eece"
    )
    current = files("travel_policy_agent").joinpath("prompts/extract-v2.txt").read_bytes()
    assert current.decode() == prompt_text("extract")
    assert versions["extract-v2"] == hashlib.sha256(current).hexdigest()
    assert current != old


def test_hotel_intent_dataset_replays_all_three_states_without_quality_claims() -> None:
    dataset = load_dataset("hotel-intent-v1")
    assert len(dataset.cases) == 10 and all(case.split == "dev" for case in dataset.cases)
    regression = dataset.cases[0]
    old_case = next(c for c in load_dataset().cases if c.case_id == "holdout-13")
    assert regression.messages == old_case.messages
    assert regression.fixture == old_case.fixture == "over-budget"
    assert regression.expected_statuses == old_case.expected_statuses
    report = asyncio.run(evaluate_dataset(dataset))
    assert report.dataset_version == "synthetic-hotel-intent-dev-v1"
    assert report.case_count == report.passed == 10
    assert report.task_success_rate is None and not report.model_quality_evaluated
    assert report.provider_requests == 0
    states = set()
    for spec, outcome in zip(dataset.cases, report.cases, strict=True):
        assert tuple(t.draft.needs_hotel for t in outcome.turns) == spec.expected_hotel_by_turn
        for turn in outcome.turns:
            state = turn.draft.needs_hotel
            states.add(state)
            if state is None:
                assert turn.status == "NEEDS_INPUT"
                assert turn.draft.return_date == dataset.expected_trip.return_date
                assert turn.usage.tool_calls == 0 and not turn.tool_executions
            elif state is False:
                assert all(tool.name != "search_hotels" for tool in turn.tool_executions)
                assert all(a.plan.hotel is None for a in turn.assessments)
            else:
                assert any(tool.name == "search_hotels" for tool in turn.tool_executions)
    assert states == {None, False, True}


def test_hotel_intent_labels_only_score_and_do_not_drive_replay() -> None:
    dataset = load_dataset("hotel-intent-v1")
    case = next(c for c in dataset.cases if c.fixture == "hotel-clarification")
    changed = dataset.model_dump()
    changed["cases"] = [{**case.model_dump(), "expected_hotel_by_turn": [False, True]}]
    report = asyncio.run(evaluate_dataset(EvaluationDataset.model_validate(changed)))
    assert report.passed == 0
    assert report.failure_counts == {"hotel_intent_mismatch": 1}
    assert report.cases[0].turns[0].draft.needs_hotel is None
    assert report.cases[0].actual_statuses == case.expected_statuses
    assert report.cases[0].actual_request == dataset.expected_trip
    assert report.dataset_sha256 != hashlib.sha256(dataset.model_dump_json().encode()).hexdigest()


def test_hotel_intent_labels_must_match_message_count() -> None:
    case = load_dataset("hotel-intent-v1").cases[0]
    with pytest.raises(ValidationError, match="Hotel intent labels"):
        EvaluationCase.model_validate({**case.model_dump(), "expected_hotel_by_turn": [None, True]})


@pytest.mark.parametrize(
    "arguments",
    [
        ["--dataset", "hotel-intent-v1", "--split", "holdout"],
        ["--dataset", "hotel-intent-v1", "--case-id", "holdout-13"],
        ["--dataset", "unknown"],
    ],
)
def test_hotel_dataset_cannot_be_mistaken_for_holdout(
    monkeypatch: pytest.MonkeyPatch, arguments: list[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["travel-agent-eval", *arguments])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


def test_cli_selects_hotel_regression_dataset(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["travel-agent-eval", "--dataset", "hotel-intent-v1", "--case-id", "hotel-dev-01"],
    )
    main()
    report = EvaluationReport.model_validate_json(capsys.readouterr().out)
    assert report.dataset_version == "synthetic-hotel-intent-dev-v1"
    assert report.case_count == report.passed == 1
    assert report.cases[0].actual_statuses == ("NO_COMPLIANT_OPTION",)
    assert report.cases[0].actual_request is not None
    assert report.cases[0].actual_request.needs_hotel is True


def test_hotel_intent_oracle_is_not_sent_to_remote_model() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        content = request.content.decode()
        for label in ("hotel-dev-", "expected_hotel_by_turn", "expected_statuses", "fixture"):
            assert label not in content
        return httpx.Response(401)

    model = AzureChatModel(settings(), limits(), transport=httpx.MockTransport(handle))
    report = asyncio.run(
        evaluate_dataset(load_dataset("hotel-intent-v1"), provider=model, case_id="hotel-dev-01")
    )
    assert report.provider_requests == 1 and report.passed == 0
    assert report.cases[0].calls[0].prompt_version == "extract-v2"


def test_hotel_quote_regression_detects_original_missing_intent() -> None:
    patch = load_demo().demo.request.model_dump_json(exclude={"needs_hotel"})
    model = mocked(response(patch))
    report = asyncio.run(
        evaluate_dataset(load_dataset("hotel-intent-v1"), provider=model, case_id="hotel-dev-01")
    )
    assert report.passed == 0 and report.provider_requests == 1
    assert report.failure_counts == {
        "status_mismatch": 1,
        "extraction_mismatch": 1,
        "hotel_intent_mismatch": 1,
    }
    turn = report.cases[0].turns[0]
    assert turn.status == "NEEDS_INPUT" and turn.draft.needs_hotel is None
    assert turn.usage.tool_calls == 0 and not turn.assessments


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
    assert report.schema_version == "2"
    assert EvaluationReport.model_validate_json(report.model_dump_json()) == report
    assert tuple(turn.turn for turn in clarification.turns) == (1, 2)
    first, second = clarification.turns
    assert first.status == "NEEDS_INPUT"
    assert first.draft.origin == "BJS" and first.draft.return_date is None
    assert first.tool_executions == ()
    assert first.assessments == ()
    assert second.request == load_dataset().expected_trip
    assert len(second.tool_executions) == clarification.tool_calls == 4
    assert all(record.turn == 2 and record.outcome == "ok" for record in second.tool_executions)
    assert second.recommended_candidate_id in second.eligible_candidate_ids
    candidate = second.assessments[0]
    assert candidate.plan.total_cents == 250000
    assert candidate.plan.nights == 2
    assert candidate.selection.outbound_quote_id == candidate.plan.outbound.quote_id
    assert candidate.status == "compliant"
    assert all(check.status == "pass" for check in candidate.checks)
    assert candidate.citations
    policy_trace = second.tool_executions[-1]
    assert set(candidate.citations) <= set(policy_trace.citations)
    assert all(
        check.evidence in candidate.citations
        for check in candidate.checks
        if check.evidence is not None
    )
    for case in report.cases:
        assert sum(turn.usage.model_calls for turn in case.turns) == case.model_requests
        assert sum(turn.usage.tool_calls for turn in case.turns) == case.tool_calls
        assert all(record.elapsed_ms >= 0 for turn in case.turns for record in turn.tool_executions)
    missing = next(case for case in report.cases if case.case_id == "dev-05")
    assert missing.turns[-1].assessments[0].missing_clauses
    over_budget = next(case for case in report.cases if case.case_id == "dev-06")
    assert over_budget.turns[-1].eligible_candidate_ids == ()
    assert any(
        check.rule_id == "outbound-budget" and check.status == "fail"
        for check in over_budget.turns[-1].assessments[0].checks
    )
    no_quotes = next(case for case in report.cases if case.case_id == "dev-07")
    assert no_quotes.turns[-1].tool_executions[0].quote_ids == ()
    assert no_quotes.turns[-1].tool_executions[0].outcome == "ok"
    rendered = report.model_dump_json()
    assert POLICY_QUERY not in rendered
    assert all(case.messages[0] not in rendered for case in load_dataset().cases)
    assert '"text":' not in rendered and '"source":' not in rendered
    assert all(
        clause.source not in rendered for clause in document_from_policy(load_demo().policy).clauses
    )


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
    assert report.cases[0].turns[0].error_code == "HTTP_401"
    assert report.cases[0].turns[0].tool_executions == ()


def test_report_retains_partial_tool_failure_without_raw_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    execute = ReadOnlyTools.execute

    async def fail_return(
        self: ReadOnlyTools, call: ToolCall, request: TripRequest, *, as_of: datetime
    ) -> ToolObservation:
        if call.arguments.get("origin") == request.destination:
            raise AgentError("TOOL_UNAVAILABLE", "private-error-detail")
        return await execute(self, call, request, as_of=as_of)

    monkeypatch.setattr(ReadOnlyTools, "execute", fail_return)
    report = asyncio.run(evaluate_dataset(load_dataset(), case_id="dev-03"))
    assert report.case_count == 1 and report.passed == 0
    case = report.cases[0]
    assert case.actual_statuses == ("NEEDS_INPUT", "FAILED")
    assert case.tool_calls == 2
    turn = case.turns[-1]
    assert turn.error_code == "TOOL_UNAVAILABLE"
    assert [record.outcome for record in turn.tool_executions] == ["ok", "failed"]
    assert turn.tool_executions[0].quote_ids
    assert turn.tool_executions[1].error_code == "TOOL_UNAVAILABLE"
    assert turn.assessments == ()
    assert "private-error-detail" not in report.model_dump_json()
    assert EvaluationReport.model_validate_json(report.model_dump_json()) == report


@pytest.mark.parametrize(
    ("split", "case_id"),
    [("dev", "dev-03"), ("all", "dev-04"), ("holdout", "holdout-01")],
)
def test_exact_case_selection(split: Literal["dev", "holdout", "all"], case_id: str) -> None:
    report = asyncio.run(evaluate_dataset(load_dataset(), split=split, case_id=case_id))
    assert report.case_count == report.passed == 1
    assert report.cases[0].case_id == case_id
    assert report.provider_requests == 0


@pytest.mark.parametrize(
    ("case_id", "limit"),
    [("missing-case", None), ("holdout-01", None), ("dev-03", 1), ("dev-03", 0)],
)
def test_invalid_selection_never_calls_provider(case_id: str, limit: int | None) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        pytest.fail("Invalid selection must fail before any provider request.")

    model = AzureChatModel(settings(), limits(), transport=httpx.MockTransport(handle))
    with pytest.raises(ValueError):
        asyncio.run(evaluate_dataset(load_dataset(), provider=model, case_id=case_id, limit=limit))
    assert model.records == []


def test_cli_case_selection_outputs_only_requested_case(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["travel-agent-eval", "--case-id", "dev-03"])
    main()
    report = EvaluationReport.model_validate_json(capsys.readouterr().out)
    assert report.schema_version == "2"
    assert report.case_count == report.passed == 1
    assert report.cases[0].case_id == "dev-03"


@pytest.mark.parametrize(
    "selection",
    [
        ["--case-id", "missing-case"],
        ["--case-id", "holdout-01"],
        ["--case-id", "dev-03", "--limit", "1"],
    ],
)
def test_cli_invalid_selection_precedes_remote_configuration(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], selection: list[str]
) -> None:
    monkeypatch.setattr(
        "sys.argv", ["travel-agent-eval", "--mode", "true_sota", "--allow-live", *selection]
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    output = capsys.readouterr().err
    assert "Live mode requires" not in output
    assert "case" in output.lower()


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
