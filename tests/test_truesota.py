import asyncio
import json
from decimal import Decimal

import httpx
import pytest
from pydantic import BaseModel, JsonValue, SecretStr, ValidationError

from travel_policy_agent.agent_demo import search_action
from travel_policy_agent.agent_models import (
    AgentError,
    ModelContext,
    ToolObservation,
    TripDraft,
    UserMessage,
)
from travel_policy_agent.evaluation import EvaluationReport, evaluate_dataset, load_dataset
from travel_policy_agent.evaluation import main as evaluation_main
from travel_policy_agent.fixtures import load_demo
from travel_policy_agent.guidance_demo import POLICY_QUERY
from travel_policy_agent.knowledge import document_from_policy
from travel_policy_agent.model_runtime import CostLimits, prompt_text, prompt_versions
from travel_policy_agent.tools import tool_schemas
from travel_policy_agent.truesota_model import TrueSotaModel, TrueSotaSettings
from travel_policy_agent.truesota_probe import main as probe_main

KEY = "fake-truesota-key"
MODEL = "gpt-6-luna"


def changed[T: BaseModel](value: T, **updates: object) -> T:
    return type(value).model_validate({**value.model_dump(), **updates})


def settings() -> TrueSotaSettings:
    return TrueSotaSettings(api_key=SecretStr(KEY), model=MODEL)


def limits() -> CostLimits:
    return CostLimits(
        max_requests=100,
        max_cost_usd=Decimal("10"),
        input_usd_per_million=Decimal("1"),
        output_usd_per_million=Decimal("2"),
    )


def context() -> ModelContext:
    demo = load_demo().demo
    return ModelContext(
        run_id="run-1",
        messages=(UserMessage(text="Synthetic trip request."),),
        draft=TripDraft(),
        request=demo.request,
        as_of=demo.as_of,
        observations=(),
        tool_schemas_json=json.dumps(tool_schemas(include_policy=True)),
    )


def text_item(text: str) -> dict[str, JsonValue]:
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }


def function(name: str, arguments: object, call_id: str = "call-1") -> dict[str, JsonValue]:
    return {
        "type": "function_call",
        "id": "fc-" + call_id,
        "call_id": call_id,
        "name": name,
        "arguments": json.dumps(arguments),
        "status": "completed",
    }


REASONING: dict[str, JsonValue] = {
    "type": "reasoning",
    "id": "rs-1",
    "summary": [],
    "encrypted_content": "opaque-test-reasoning",
}


def response(*items: dict[str, JsonValue], status: str = "completed") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "mock-reported-model",
            "status": status,
            "output": items,
            "usage": {"input_tokens": 100, "output_tokens": 20},
        },
    )


def model_with(*replies: httpx.Response) -> tuple[TrueSotaModel, list[httpx.Request]]:
    queue = iter(replies)
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return next(queue)

    return TrueSotaModel(settings(), limits(), transport=httpx.MockTransport(handle)), requests


def test_independent_environment_never_uses_azure_or_openai_keys() -> None:
    unrelated = {"AZURE_OPENAI_API_KEY": "company-key", "OPENAI_API_KEY": "another-key"}
    with pytest.raises(AgentError) as error:
        TrueSotaSettings.from_env(unrelated)
    assert error.value.code == "TRUE_SOTA_CONFIG"
    config = TrueSotaSettings.from_env(
        {
            **unrelated,
            "TRUE_SOTA_API_KEY": KEY,
            "TRUE_SOTA_MODEL": MODEL,
        }
    )
    assert config.responses_url == "https://true-sota.com/v1/responses"
    assert config.api_key.get_secret_value() == KEY
    assert KEY not in repr(config)


@pytest.mark.parametrize(
    "url",
    [
        "http://true-sota.com",
        "https://true-sota.com",
        "https://true-sota.com/",
        "https://true-sota.com.evil.invalid",
        "https://example.openai.azure.com",
        "https://user:secret@true-sota.com",
        "https://true-sota.com:444",
        "https://true-sota.com?key=secret",
        "https://true-sota.com/#fragment",
        "https://true-sota.com/v1/responses",
    ],
)
def test_rejects_wrong_hosts_and_ambiguous_routes(url: str) -> None:
    with pytest.raises(ValidationError):
        changed(settings(), base_url=SecretStr(url))


@pytest.mark.parametrize("base", ["https://true-sota.com/v1", "https://true-sota.com/v1/"])
def test_explicit_v1_prefix_is_preserved(base: str) -> None:
    assert (
        changed(settings(), base_url=SecretStr(base)).responses_url
        == "https://true-sota.com/v1/responses"
    )


def test_requires_live_opt_in() -> None:
    with pytest.raises(AgentError, match="explicit authorization"):
        TrueSotaModel(settings(), limits())
    with pytest.raises(AgentError, match="MockTransport"):
        TrueSotaModel(settings(), limits(), transport=httpx.AsyncHTTPTransport())


def test_extract_uses_responses_and_records_real_usage() -> None:
    model, requests = model_with(response(text_item('{"needs_hotel":true}')))
    assert json.loads(asyncio.run(model.extract(context()))) == {"needs_hotel": True}
    request = requests[0]
    assert str(request.url) == "https://true-sota.com/v1/responses"
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert "api-key" not in request.headers
    payload = json.loads(request.content)
    assert payload["model"] == MODEL
    assert payload["text"] == {"format": {"type": "json_object"}}
    assert payload["store"] is False
    assert payload["max_output_tokens"] == 1500
    assert "messages" not in payload and "max_completion_tokens" not in payload
    assert payload["input"][-1]["content"] == context().messages[0].text
    assert payload["input"][0] == {"role": "system", "content": prompt_text("extract")}
    assert model.records[0].prompt_version == "extract-v2"
    assert model.records[0].prompt_sha256 == prompt_versions()["extract-v2"]
    assert model.records[0].provider_model == "mock-reported-model"
    assert model.records[0].input_tokens == 100
    assert model.accounted_cost_usd == Decimal("0.00014")


def test_tool_continuation_carries_encrypted_reasoning_and_call_id() -> None:
    query = function("retrieve_policy", {"query": POLICY_QUERY})
    finish = function("finish", {"kind": "finish", "candidates": []}, "finish-1")
    model, requests = model_with(response(REASONING, query), response(REASONING, finish))
    ctx = context()
    asyncio.run(model.decide(ctx))
    observation = ToolObservation(
        call_id="call-1",
        name="retrieve_policy",
        scope="policy",
        arguments={"query": POLICY_QUERY},
        retrieval_status="unavailable",
    )
    result = asyncio.run(model.decide(changed(ctx, observations=(observation,))))
    assert json.loads(result)["kind"] == "finish"
    first = json.loads(requests[0].content)
    assert first["tool_choice"] == "required"
    assert all(tool["type"] == "function" and "function" not in tool for tool in first["tools"])
    assert first["include"] == ["reasoning.encrypted_content"]
    inputs = json.loads(requests[1].content)["input"]
    assert inputs[-3] == REASONING
    assert inputs[-2] == query
    assert inputs[-1]["type"] == "function_call_output"
    assert inputs[-1]["call_id"] == "call-1"
    assert json.loads(inputs[-1]["output"])["retrieval_status"] == "unavailable"
    assert model._histories == {}


def test_shared_adapter_keeps_runs_isolated() -> None:
    model, requests = model_with(
        response(REASONING, function("retrieve_policy", {"query": "A"}, "a")),
        response(REASONING, function("retrieve_policy", {"query": "B"}, "b")),
    )
    asyncio.run(model.decide(changed(context(), run_id="a")))
    asyncio.run(model.decide(changed(context(), run_id="b")))
    assert "opaque-test-reasoning" not in requests[1].content.decode()
    assert set(model._histories) == {"a", "b"}


@pytest.mark.parametrize("wrong", ["id", "arguments", "missing"])
def test_tool_continuation_rejects_mismatches_before_request(wrong: str) -> None:
    model, requests = model_with(response(function("retrieve_policy", {"query": POLICY_QUERY})))
    asyncio.run(model.decide(context()))
    observation = ToolObservation(
        call_id="wrong" if wrong == "id" else "call-1",
        name="retrieve_policy",
        scope="policy",
        arguments={"query": "wrong" if wrong == "arguments" else POLICY_QUERY},
    )
    observations = () if wrong == "missing" else (observation,)
    with pytest.raises(AgentError) as error:
        asyncio.run(model.decide(changed(context(), observations=observations)))
    assert error.value.code == "CONTINUATION_MISMATCH"
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("reply", "phase", "code"),
    [
        (response(text_item("{}"), status="incomplete"), "extract", "PROVIDER_INCOMPLETE"),
        (response(status="failed"), "extract", "PROVIDER_FAILED"),
        (response(text_item("not-json")), "extract", "PROVIDER_SCHEMA"),
        (
            response(
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "refusal", "refusal": "No."}],
                }
            ),
            "extract",
            "PROVIDER_REFUSAL",
        ),
        (response({"type": "web_search_call"}), "decide", "PROVIDER_SCHEMA"),
        (
            response(
                {"type": "reasoning", "summary": []},
                function("retrieve_policy", {"query": POLICY_QUERY}),
            ),
            "decide",
            "CONTINUATION_UNSUPPORTED",
        ),
        (
            response(
                function("finish", {"kind": "finish", "candidates": []}),
                function("retrieve_policy", {"query": POLICY_QUERY}, "other"),
            ),
            "decide",
            "MIXED_FINISH",
        ),
        (
            httpx.Response(200, json={"status": "completed", "output": []}),
            "extract",
            "PROVIDER_SCHEMA",
        ),
    ],
)
def test_invalid_responses_are_not_silent_success(
    reply: httpx.Response, phase: str, code: str
) -> None:
    model, requests = model_with(reply)
    with pytest.raises(AgentError) as error:
        asyncio.run(model.extract(context()) if phase == "extract" else model.decide(context()))
    assert error.value.code == code
    assert len(requests) == 1
    assert model.records[0].outcome == code
    assert (model.records[0].schema_diagnostic is not None) == (code == "PROVIDER_SCHEMA")


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (response({"type": KEY, "text": KEY}), "unsupported_output_item"),
        (
            response(
                {"type": "message", "role": "assistant", "content": [{"type": "output_text"}]}
            ),
            "missing_output_text",
        ),
        (
            response(
                {
                    "type": "function_call",
                    "call_id": "call-1",
                    "name": "finish",
                    "arguments": {"secret": KEY},
                }
            ),
            "response_item_schema",
        ),
        (
            response({"type": "message", "role": KEY, "content": []}),
            "response_item_schema",
        ),
        (httpx.Response(200, json={"status": KEY}), "response_schema"),
    ],
)
def test_responses_parser_diagnostics_are_redacted(reply: httpx.Response, reason: str) -> None:
    model, requests = model_with(reply)
    with pytest.raises(AgentError) as error:
        asyncio.run(model.decide(context()))
    assert error.value.code == "PROVIDER_SCHEMA"
    record = model.records[0]
    assert record.schema_diagnostic is not None
    assert record.schema_diagnostic.reason == reason
    assert record.schema_diagnostic.response is None
    assert record.input_tokens is None and record.estimated_cost_usd is None
    assert model.accounted_cost_usd > 0
    assert len(requests) == 1
    assert KEY not in record.model_dump_json()


@pytest.mark.parametrize("failure", ["mixed-text", "plain-text", "missing-field", "invalid-json"])
def test_final_decision_failure_has_diagnostics_in_evaluation_report(failure: str) -> None:
    bundle = load_demo()
    calls = json.loads(search_action(bundle.demo.request))["calls"]
    queries = [function(call["name"], call["arguments"], call["call_id"]) for call in calls]
    queries.append(function("retrieve_policy", {"query": POLICY_QUERY}, "policy"))
    valid_finish = function("finish", {"kind": "finish", "candidates": []})
    if failure == "mixed-text":
        final = response(REASONING, text_item(KEY), valid_finish)
    elif failure == "plain-text":
        final = response(REASONING, text_item(KEY))
    elif failure == "missing-field":
        final = response(REASONING, function("finish", {"kind": "finish"}))
    else:
        final = response(REASONING, {**valid_finish, "arguments": KEY})
    model, requests = model_with(
        response(text_item(bundle.demo.request.model_dump_json())),
        response(REASONING, *queries),
        final,
    )
    report = asyncio.run(evaluate_dataset(load_dataset(), provider=model, case_id="dev-02"))
    assert report.case_count == 1 and report.passed == 0
    assert report.failure_counts == {"status_mismatch": 1, "PROVIDER_SCHEMA": 1}
    assert report.provider_requests == len(requests) == 3
    case = report.cases[0]
    assert case.actual_statuses == ("FAILED",)
    assert case.actual_request == bundle.demo.request
    turn = case.turns[0]
    assert len(turn.tool_executions) == 4
    assert all(tool.outcome == "ok" for tool in turn.tool_executions)
    assert not turn.assessments and not turn.eligible_candidate_ids
    assert turn.recommended_candidate_id is None
    assert case.calls[0].schema_diagnostic is None
    assert case.calls[1].schema_diagnostic is None
    diagnostic = case.calls[-1].schema_diagnostic
    assert diagnostic is not None and diagnostic.response is not None
    if failure in ("mixed-text", "plain-text"):
        assert diagnostic.reason == "decision_shape"
        assert diagnostic.response.has_text
        assert diagnostic.response.tool_call_count == (1 if failure == "mixed-text" else 0)
        assert diagnostic.validation_errors == ()
    else:
        assert diagnostic.reason == "finish_arguments"
        assert diagnostic.response.function_names == ("finish",)
        assert not diagnostic.response.has_text
        issue = diagnostic.validation_errors[0]
        assert issue.path == (("candidates",) if failure == "missing-field" else ())
        assert issue.error_type == ("missing" if failure == "missing-field" else "json_invalid")
    assert report.observed_input_tokens == 300 and report.observed_output_tokens == 60
    assert report.unknown_usage_requests == 0
    assert report.estimated_known_cost_usd == report.accounted_cost_usd == Decimal("0.00042")
    rendered = report.model_dump_json()
    assert KEY not in rendered and "opaque-test-reasoning" not in rendered
    assert EvaluationReport.model_validate_json(rendered) == report


def test_budget_and_missing_run_id_stop_before_transport() -> None:
    model, requests = model_with(response(text_item("{}")))
    with pytest.raises(AgentError) as error:
        asyncio.run(model.extract(changed(context(), run_id=None)))
    assert error.value.code == "MISSING_RUN_ID"
    model.limits = changed(limits(), max_requests=1)
    asyncio.run(model.extract(context()))
    with pytest.raises(AgentError) as error:
        asyncio.run(model.extract(context()))
    assert error.value.code == "REQUEST_BUDGET"
    assert len(requests) == 1


def test_agent_evaluation_end_to_end_does_not_claim_real_model_quality() -> None:
    bundle = load_demo()
    search = json.loads(search_action(bundle.demo.request))["calls"]
    queries = [function(call["name"], call["arguments"], call["call_id"]) for call in search]
    queries.append(function("retrieve_policy", {"query": POLICY_QUERY}, "policy"))
    finish = function(
        "finish",
        {
            "kind": "finish",
            "candidates": [bundle.demo.selection.model_dump(mode="json", exclude={"policy"})],
            "citations": [
                {
                    "policy_id": clause.policy_id,
                    "version": clause.version,
                    "clause_id": clause.clause_id,
                }
                for clause in document_from_policy(bundle.policy).clauses
            ],
        },
    )
    model, requests = model_with(
        response(text_item(bundle.demo.request.model_dump_json())),
        response(REASONING, *queries),
        response(REASONING, finish),
    )
    report = asyncio.run(evaluate_dataset(load_dataset(), provider=model, limit=1))
    assert report.passed == report.case_count == 1
    assert report.mode == "true_sota_mock"
    assert report.requested_model == MODEL
    assert report.task_success_rate is None and not report.model_quality_evaluated
    assert report.observed_input_tokens == 300 and report.observed_output_tokens == 60
    assert report.provider_requests == len(requests) == 3
    assert "opaque-test-reasoning" not in report.model_dump_json()
    assert KEY not in report.model_dump_json()
    turn = report.cases[0].turns[0]
    assert report.schema_version == "2"
    assert len(turn.tool_executions) == 4
    assert [record.call_id for record in turn.tool_executions] == [
        *(call["call_id"] for call in search),
        "policy",
    ]
    assert all(record.outcome == "ok" for record in turn.tool_executions)
    assert turn.assessments[0].plan.total_cents == 250000
    assert turn.tool_executions[-1].arguments == {"query_redacted": True, "top_k": 6}
    inputs = json.loads(requests[-1].content)["input"]
    assert sum(item.get("type") == "function_call_output" for item in inputs) == 4


def test_evaluation_cli_requires_explicit_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["travel-agent-eval", "--mode", "true_sota"])
    with pytest.raises(SystemExit) as error:
        evaluation_main()
    assert error.value.code == 2


@pytest.mark.parametrize("allowed", [False, True])
def test_short_probe_is_gated_and_uses_only_dedicated_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], allowed: bool
) -> None:
    monkeypatch.setenv("TRUE_SOTA_API_KEY", KEY)
    monkeypatch.setenv("TRUE_SOTA_MODEL", MODEL)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "company-key")
    monkeypatch.delenv("TRUE_SOTA_BASE_URL", raising=False)
    monkeypatch.setattr("sys.argv", ["travel-sota-probe", *(["--allow-live"] if allowed else [])])
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return response(status="incomplete")

    client = httpx.Client(transport=httpx.MockTransport(handle))

    def factory(**kwargs: object) -> httpx.Client:
        assert kwargs == {"timeout": 30, "follow_redirects": False, "trust_env": False}
        return client

    monkeypatch.setattr("travel_policy_agent.probe.httpx.Client", factory)
    if allowed:
        probe_main()
        output = capsys.readouterr()
        result = json.loads(output.out)
        assert result["requested_model"] == MODEL
        assert result["model"] == "mock-reported-model"
        assert result["finish_reason"] == "length"
        assert KEY not in output.out + output.err
        assert len(requests) == 1
        assert requests[0].headers["Authorization"] == "Bearer " + KEY
        assert str(requests[0].url) == "https://true-sota.com/v1/responses"
        assert "company-key" not in str(requests[0].headers)
        assert json.loads(requests[0].content)["max_output_tokens"] == 128
    else:
        with pytest.raises(SystemExit) as error:
            probe_main()
        assert error.value.code == 2 and not requests
        client.close()


def mock_probe(
    monkeypatch: pytest.MonkeyPatch,
    reply: httpx.Response,
    *,
    list_models: bool = False,
    allow_live: bool = True,
) -> list[httpx.Request]:
    monkeypatch.setenv("TRUE_SOTA_API_KEY", KEY)
    monkeypatch.setenv("TRUE_SOTA_MODEL", MODEL)
    monkeypatch.delenv("TRUE_SOTA_BASE_URL", raising=False)
    monkeypatch.setattr(
        "sys.argv",
        [
            "travel-sota-probe",
            *(["--allow-live"] if allow_live else []),
            *(["--list-models"] if list_models else []),
        ],
    )
    requests: list[httpx.Request] = []
    client_type = httpx.Client

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return reply

    def factory(**kwargs: object) -> httpx.Client:
        assert kwargs == {"timeout": 30, "follow_redirects": False, "trust_env": False}
        return client_type(transport=httpx.MockTransport(handle))

    monkeypatch.setattr("travel_policy_agent.probe.httpx.Client", factory)
    return requests


@pytest.mark.parametrize("ids", [[MODEL, "other-model"], ["other-model"], []])
def test_list_models_is_one_get_with_no_generation(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ids: list[str],
) -> None:
    requests = mock_probe(
        monkeypatch,
        httpx.Response(200, json={"data": [{"id": name, "private": KEY} for name in ids]}),
        list_models=True,
    )
    probe_main()
    output = capsys.readouterr()
    result = json.loads(output.out)
    assert result == {
        "requested_model": MODEL,
        "requested_model_listed": MODEL in ids,
        "model_count": len(ids),
        "models": ids,
    }
    assert KEY not in output.out + output.err
    assert "no generation" in output.err
    assert len(requests) == 1
    assert requests[0].method == "GET" and requests[0].content == b""
    assert str(requests[0].url) == "https://true-sota.com/v1/models"
    assert requests[0].headers["Authorization"] == "Bearer " + KEY


def test_list_models_requires_network_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = mock_probe(monkeypatch, httpx.Response(200), list_models=True, allow_live=False)
    with pytest.raises(SystemExit) as error:
        probe_main()
    assert error.value.code == 2 and not requests


@pytest.mark.parametrize(
    ("code", "category"),
    [
        ("model_not_found", "MODEL_UNAVAILABLE"),
        ("no_available_channel", "NO_ROUTE_FOR_KEY"),
        ("endpoint_not_found", "ENDPOINT_UNAVAILABLE"),
        ("invalid_api_key", "AUTHENTICATION"),
        ("not_found", "UNCLASSIFIED"),
    ],
)
def test_gateway_error_classification_never_prints_raw_details(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    code: str,
    category: str,
) -> None:
    requests = mock_probe(
        monkeypatch,
        httpx.Response(404, json={"error": {"code": code, "message": KEY}}),
        list_models=True,
    )
    with pytest.raises(SystemExit) as error:
        probe_main()
    output = capsys.readouterr()
    assert f"HTTP 404 [{category}]" in str(error.value)
    assert KEY not in str(error.value) + output.out + output.err
    assert len(requests) == 1


def test_non_json_error_remains_explicit_and_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = mock_probe(monkeypatch, httpx.Response(404, text=f"<html>{KEY}</html>"))
    with pytest.raises(SystemExit) as error:
        probe_main()
    assert "[NON_JSON_ERROR]" in str(error.value) and KEY not in str(error.value)
    assert len(requests) == 1


def test_invalid_model_list_does_not_trigger_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = mock_probe(
        monkeypatch,
        httpx.Response(200, json={"models": [KEY]}),
        list_models=True,
    )
    with pytest.raises(SystemExit, match="Unexpected model-list format"):
        probe_main()
    assert len(requests) == 1 and requests[0].method == "GET"
