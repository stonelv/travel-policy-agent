import asyncio
import json
from datetime import datetime

import pytest
from langsmith.run_helpers import get_tracing_context
from pydantic import ValidationError

from travel_policy_agent.agent import AgentSession
from travel_policy_agent.agent_demo import make_demo, run_demo, search_action
from travel_policy_agent.agent_models import (
    AgentError,
    Limits,
    ModelContext,
    RunResult,
    ToolCall,
    ToolObservation,
    TransientModelError,
)
from travel_policy_agent.fixtures import load_demo
from travel_policy_agent.models import Catalog, PolicyReference, TripRequest
from travel_policy_agent.scripted_model import ExtractionStep, ModelAdapter, ScriptedModel
from travel_policy_agent.tools import ReadOnlyTools, tool_schemas


def finish(**updates: object) -> str:
    ids = load_demo().demo.selection.model_dump(mode="json", exclude={"policy"})
    return json.dumps({"kind": "finish", "candidates": [{**ids, **updates}]})


def script(
    *,
    extraction: str | None = None,
    actions: tuple[str, ...] | None = None,
) -> ScriptedModel:
    request = load_demo().demo.request
    return ScriptedModel(
        (
            ExtractionStep(
                "complete", request.model_dump_json() if extraction is None else extraction
            ),
        ),
        (search_action(request), finish()) if actions is None else actions,
    )


def session(model: ModelAdapter | None = None, *, limits: Limits | None = None) -> AgentSession:
    bundle = load_demo()
    return AgentSession(
        script() if model is None else model,
        bundle.catalog,
        PolicyReference(policy_id=bundle.policy.policy_id, version=bundle.policy.version),
        as_of=bundle.demo.as_of,
        limits=limits,
    )


def run(model: ModelAdapter, *, limits: Limits | None = None) -> RunResult:
    return asyncio.run(session(model, limits=limits).advance("complete"))


def one_call(
    *,
    call_id: str = "flight",
    name: str = "search_flights",
    arguments: dict[str, object] | None = None,
) -> str:
    return json.dumps(
        {
            "kind": "tools",
            "calls": [
                {
                    "call_id": call_id,
                    "name": name,
                    "arguments": (
                        {"origin": "BJS", "destination": "SHA", "travel_date": "2027-01-12"}
                        if arguments is None
                        else arguments
                    ),
                }
            ],
        }
    )


def assert_failure(result: RunResult, code: str) -> None:
    assert result.status == "FAILED"
    assert result.error is not None
    assert result.error.code == code
    assert result.candidates == ()
    assert result.events[-1].detail == code


def test_complete_demo() -> None:
    results = asyncio.run(run_demo("complete"))
    assert len(results) == 1
    result = results[0]
    assert result.status == "CANDIDATES_READY"
    assert result.mode == "offline_scripted"
    assert result.candidates[0].total_cents == 250000
    assert result.candidates[0].nights == 2
    assert result.usage.model_calls == 3
    assert result.usage.tool_calls == 3
    assert result.error is None
    assert "messages" not in result.model_dump()
    assert "observations" not in result.model_dump()
    assert "action" not in result.model_dump()


def test_multiturn_clarification_preserves_draft_and_stops_tools() -> None:
    first, second = asyncio.run(run_demo("clarification"))
    assert first.status == "NEEDS_INPUT"
    assert first.draft.origin == "BJS"
    assert first.draft.return_date is None
    assert first.draft.needs_hotel is None
    assert len(first.questions) == 2
    assert first.usage.model_calls == 1
    assert first.usage.tool_calls == 0
    assert first.candidates == ()
    assert second.run_id == first.run_id
    assert (first.revision, second.revision) == (1, 2)
    assert second.status == "CANDIDATES_READY"
    assert second.request == load_demo().demo.request
    assert second.usage.model_calls == 3
    assert second.usage.tool_calls == 3


def test_no_results_is_not_a_tool_error_or_invented_candidate() -> None:
    result = asyncio.run(run_demo("no-results"))[0]
    assert result.status == "NO_RESULTS"
    assert result.candidates == ()
    assert result.error is None
    assert result.usage.tool_calls == 3


def test_no_hotel_requires_explicit_false_and_skips_hotel_tool() -> None:
    request = TripRequest.model_validate(
        {**load_demo().demo.request.model_dump(), "needs_hotel": False}
    )
    result = run(
        script(
            extraction=request.model_dump_json(),
            actions=(search_action(request), finish(hotel_quote_id=None)),
        )
    )
    assert result.status == "CANDIDATES_READY"
    assert result.candidates[0].hotel is None
    assert result.candidates[0].total_cents == 170000
    assert result.usage.tool_calls == 2


@pytest.mark.parametrize(
    "response", ["not json", "[]", '{"grade":"executive"}', '{"needs_hotel":"yes"}']
)
def test_invalid_extraction_fails_without_tools(response: str) -> None:
    result = run(script(extraction=response))
    assert_failure(result, "INVALID_EXTRACTION")
    assert result.usage.model_calls == 1
    assert result.usage.tool_calls == 0


def test_invalid_dates_can_be_corrected_in_next_turn() -> None:
    request = load_demo().demo.request
    invalid = {**request.model_dump(mode="json"), "return_date": "2027-01-11"}
    model = ScriptedModel(
        (
            ExtractionStep("complete", json.dumps(invalid)),
            ExtractionStep("correct", '{"return_date":"2027-01-14"}'),
        ),
        (search_action(request), finish()),
    )

    async def scenario() -> None:
        agent = session(model)
        first = await agent.advance("complete")
        assert first.status == "NEEDS_INPUT"
        assert first.usage.tool_calls == 0
        assert "correct" in first.questions[0]
        second = await agent.advance("correct")
        assert second.status == "CANDIDATES_READY"
        assert second.request == request

    asyncio.run(scenario())


def test_explicit_null_clears_a_previously_extracted_field() -> None:
    model = ScriptedModel(
        (
            ExtractionStep("first", '{"origin":"BJS","destination":"SHA"}'),
            ExtractionStep("second", '{"origin":null}'),
        ),
        (),
    )

    async def scenario() -> None:
        agent = session(model)
        await agent.advance("first")
        result = await agent.advance("second")
        assert result.draft.origin is None
        assert result.draft.destination == "SHA"
        assert result.status == "NEEDS_INPUT"
        assert result.usage.tool_calls == 0

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("message", "patch", "expected"),
    [
        ("What is the hotel budget?", "{}", True),
        ("I withdraw my hotel decision; it is undecided.", '{"needs_hotel":null}', None),
        ("Actually, no hotel is needed.", '{"needs_hotel":false}', False),
    ],
)
def test_hotel_patch_preserves_withdraws_or_replaces_prior_confirmation(
    message: str, patch: str, expected: bool | None
) -> None:
    request = load_demo().demo.request
    model = ScriptedModel(
        (
            ExtractionStep("first", request.model_dump_json(exclude={"return_date"})),
            ExtractionStep(message, patch),
        ),
        (),
    )

    async def scenario() -> None:
        agent = session(model)
        first = await agent.advance("first")
        assert first.draft.needs_hotel is True
        result = await agent.advance(message)
        assert result.draft.needs_hotel is expected
        assert result.draft.origin == request.origin
        assert result.draft.departure_date == request.departure_date
        assert result.status == "NEEDS_INPUT"
        assert result.usage.tool_calls == 0

    asyncio.run(scenario())


def test_past_dates_request_correction() -> None:
    payload = {
        **load_demo().demo.request.model_dump(mode="json"),
        "departure_date": "2026-12-01",
        "return_date": "2026-12-02",
    }
    result = run(script(extraction=json.dumps(payload)))
    assert result.status == "NEEDS_INPUT"
    assert "past" in result.questions[0]
    assert result.usage.tool_calls == 0


@pytest.mark.parametrize("name", ["create_booking", "approve", "shell", "retrieve_policy"])
def test_non_allowlisted_tools_are_rejected(name: str) -> None:
    result = run(script(actions=(one_call(name=name),)))
    assert_failure(result, "UNKNOWN_TOOL")
    assert result.usage.tool_calls == 0


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"origin": "BJS", "destination": "SHA", "travel_date": "invalid"},
        {"origin": "BJS", "destination": "SHA", "travel_date": "2027-01-12", "price_cents": 1},
        {
            "origin": "BJS",
            "destination": "SHA",
            "travel_date": "2027-01-12",
            "employee_id": "other",
        },
    ],
)
def test_invalid_tool_arguments_are_rejected(arguments: dict[str, object]) -> None:
    result = run(script(actions=(one_call(arguments=arguments),)))
    assert_failure(result, "INVALID_TOOL_ARGUMENTS")
    assert result.usage.tool_calls == 0


def test_queries_cannot_change_trip_scope() -> None:
    result = run(
        script(
            actions=(
                one_call(
                    arguments={"origin": "BJS", "destination": "CAN", "travel_date": "2027-01-12"}
                ),
            )
        )
    )
    assert_failure(result, "TOOL_OUT_OF_SCOPE")


@pytest.mark.parametrize(
    "action",
    [
        "not json",
        '{"kind":"approve"}',
        '{"kind":"tools","calls":[]}',
        '{"kind":"finish","candidates":[],"approved":true}',
    ],
)
def test_invalid_actions_fail(action: str) -> None:
    result = run(script(actions=(action,)))
    assert_failure(result, "INVALID_ACTION")
    assert result.usage.tool_calls == 0


@pytest.mark.parametrize("field", ["price_cents", "total_cents", "approved", "policy"])
def test_model_cannot_supply_prices_policy_or_approval(field: str) -> None:
    result = run(script(actions=(search_action(load_demo().demo.request), finish(**{field: 1}))))
    assert_failure(result, "INVALID_ACTION")


@pytest.mark.parametrize(
    "updates",
    [
        {"outbound_quote_id": "invented"},
        {"outbound_quote_id": "flight-other-city-v1"},
        {"outbound_quote_id": "flight-return-economy-v1"},
        {"hotel_quote_id": "hotel-other-city-v1"},
        {"hotel_quote_id": None},
    ],
)
def test_candidates_must_use_correct_scoped_retrieved_ids(updates: dict[str, object]) -> None:
    result = run(script(actions=(search_action(load_demo().demo.request), finish(**updates))))
    assert_failure(result, "INVALID_CANDIDATE")


def test_duplicate_candidates_are_rejected() -> None:
    candidate = load_demo().demo.selection.model_dump(mode="json", exclude={"policy"})
    action = json.dumps({"kind": "finish", "candidates": [candidate, candidate]})
    result = run(script(actions=(search_action(load_demo().demo.request), action)))
    assert_failure(result, "INVALID_CANDIDATE")


def test_finish_before_query_is_rejected() -> None:
    assert_failure(run(script(actions=(finish(),))), "INCOMPLETE_SEARCH")


def test_cannot_claim_no_results_without_checking_all_components() -> None:
    assert_failure(
        run(script(actions=(one_call(), '{"kind":"finish","candidates":[]}'))),
        "INCOMPLETE_SEARCH",
    )


def test_cannot_claim_no_results_when_quotes_exist() -> None:
    result = run(
        script(
            actions=(search_action(load_demo().demo.request), '{"kind":"finish","candidates":[]}')
        )
    )
    assert_failure(result, "INVALID_FINISH")


def test_tool_batch_budget_is_checked_before_execution() -> None:
    result = run(script(), limits=Limits(tool_calls=2))
    assert_failure(result, "TOOL_CALL_LIMIT")
    assert result.usage.tool_calls == 0


def test_tool_budget_accumulates_across_batches() -> None:
    calls = [json.loads(one_call(call_id=f"flight-{index}"))["calls"][0] for index in range(8)]
    batch = json.dumps({"kind": "tools", "calls": calls})
    result = run(script(actions=(batch, one_call(call_id="ninth"))))
    assert_failure(result, "TOOL_CALL_LIMIT")
    assert result.usage.tool_calls == 8


def test_duplicate_call_ids_in_batch_are_rejected_before_execution() -> None:
    call = json.loads(one_call())["calls"][0]
    result = run(script(actions=(json.dumps({"kind": "tools", "calls": [call, call]}),)))
    assert_failure(result, "DUPLICATE_CALL_ID")
    assert result.usage.tool_calls == 0


def test_duplicate_call_id_across_batches_is_rejected() -> None:
    result = run(script(actions=(one_call(), one_call())))
    assert_failure(result, "DUPLICATE_CALL_ID")
    assert result.usage.tool_calls == 1


def test_model_loop_terminates_at_budget() -> None:
    actions = tuple(one_call(call_id=f"call-{index}") for index in range(5))
    result = run(script(actions=actions))
    assert_failure(result, "MODEL_CALL_LIMIT")
    assert result.usage.model_calls == 4
    assert result.usage.tool_calls == 3


def test_extraction_counts_toward_model_budget() -> None:
    result = run(script(), limits=Limits(model_calls=1))
    assert_failure(result, "MODEL_CALL_LIMIT")
    assert result.usage.model_calls == 1
    assert result.usage.tool_calls == 0


def test_model_response_size_is_bounded() -> None:
    assert_failure(run(script(extraction=" " * 16001)), "MODEL_OUTPUT_LIMIT")


class TransientScript(ScriptedModel):
    def __init__(self, failures: int) -> None:
        request = load_demo().demo.request
        super().__init__(
            (ExtractionStep("complete", request.model_dump_json()),),
            (search_action(request), finish()),
        )
        self.failures = failures

    async def extract(self, context: ModelContext) -> str:
        if self.failures:
            self.failures -= 1
            raise TransientModelError("Transient synthetic failure.")
        return await super().extract(context)


def test_one_transient_retry_is_counted_in_budget() -> None:
    result = run(TransientScript(1))
    assert result.status == "CANDIDATES_READY"
    assert result.usage.model_calls == 4
    assert any(event.detail == "transient_failure_retry" for event in result.events)


def test_repeated_transient_failure_is_explicit() -> None:
    result = run(TransientScript(2))
    assert_failure(result, "MODEL_UNAVAILABLE")
    assert result.usage.model_calls == 2


def test_retry_cannot_bypass_request_budget() -> None:
    result = run(TransientScript(1), limits=Limits(model_calls=1))
    assert_failure(result, "MODEL_CALL_LIMIT")
    assert result.usage.model_calls == 1


class SlowScript(ScriptedModel):
    async def extract(self, context: ModelContext) -> str:
        await asyncio.sleep(0.2)
        return await super().extract(context)


def test_model_deadline_is_enforced() -> None:
    model = SlowScript(
        (ExtractionStep("complete", load_demo().demo.request.model_dump_json()),), ()
    )
    result = run(model, limits=Limits(timeout_seconds=0.03))
    assert_failure(result, "DEADLINE_EXCEEDED")


class SlowTools(ReadOnlyTools):
    async def execute(
        self, call: ToolCall, request: TripRequest, *, as_of: datetime
    ) -> ToolObservation:
        await asyncio.sleep(0.2)
        return await super().execute(call, request, as_of=as_of)


def test_tool_deadline_is_enforced() -> None:
    agent = session(limits=Limits(timeout_seconds=0.03))
    agent.tools = SlowTools(load_demo().catalog)
    result = asyncio.run(agent.advance("complete"))
    assert_failure(result, "DEADLINE_EXCEEDED")
    record = result.tool_executions[0]
    assert record.outcome == "failed"
    assert record.error_code == "DEADLINE_EXCEEDED"
    assert record.elapsed_ms > 0
    assert record.quote_ids == ()


class FailingTools(ReadOnlyTools):
    async def execute(
        self, call: ToolCall, request: TripRequest, *, as_of: datetime
    ) -> ToolObservation:
        raise AgentError("TOOL_UNAVAILABLE", "Synthetic tool failure.")


def test_tool_failure_is_not_empty_search_success() -> None:
    agent = session()
    agent.tools = FailingTools(load_demo().catalog)
    result = asyncio.run(agent.advance("complete"))
    assert_failure(result, "TOOL_UNAVAILABLE")
    assert result.usage.tool_calls == 1
    assert len(result.tool_executions) == 1
    record = result.tool_executions[0]
    assert record.outcome == "failed"
    assert record.error_code == "TOOL_UNAVAILABLE"
    assert "Synthetic tool failure." not in record.model_dump_json()
    assert record.arguments == {"origin": "BJS", "destination": "SHA", "travel_date": "2027-01-12"}


class ObservingModel(ScriptedModel):
    async def extract(self, context: ModelContext) -> str:
        assert get_tracing_context()["enabled"] is False
        schemas = json.loads(context.tool_schemas_json)
        assert set(schemas) == {"search_flights", "search_hotels"}
        assert context.as_of == load_demo().demo.as_of
        return await super().extract(context)

    async def decide(self, context: ModelContext) -> str:
        if not context.observations:
            assert context.request is not None
            return search_action(context.request)
        assert {observation.scope for observation in context.observations} == {
            "outbound",
            "return",
            "hotel",
        }
        assert all(observation.quotes for observation in context.observations)
        return finish()


def test_model_receives_real_tool_observations_and_tracing_stays_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    model = ObservingModel(
        (ExtractionStep("complete", load_demo().demo.request.model_dump_json()),), ()
    )
    assert run(model).status == "CANDIDATES_READY"


def test_scripts_never_silently_interpret_unexpected_input() -> None:
    assert_failure(asyncio.run(session().advance("different message")), "SCRIPT_MISMATCH")
    assert_failure(run(script(actions=())), "SCRIPT_EXHAUSTED")


@pytest.mark.parametrize("message", ["", "   ", "x" * 4001])
def test_invalid_messages_do_not_advance_session(message: str) -> None:
    agent = session()
    with pytest.raises(AgentError, match="Message"):
        asyncio.run(agent.advance(message))
    assert agent.result().revision == 0
    assert agent.result().status == "NEW"


def test_message_count_is_bounded() -> None:
    model = ScriptedModel(tuple(ExtractionStep(str(index), "{}") for index in range(9)), ())

    async def scenario() -> None:
        agent = session(model)
        for index in range(8):
            assert (await agent.advance(str(index))).status == "NEEDS_INPUT"
        with pytest.raises(AgentError) as error:
            await agent.advance("8")
        assert error.value.code == "CONTEXT_LIMIT"
        assert agent.result().revision == 8

    asyncio.run(scenario())


def test_finished_session_cannot_be_replayed() -> None:
    async def scenario() -> None:
        agent = session()
        first = await agent.advance("complete")
        with pytest.raises(AgentError) as error:
            await agent.advance("complete")
        assert error.value.code == "INVALID_STATE"
        assert agent.result() == first

    asyncio.run(scenario())


def test_busy_session_rejects_parallel_turn_and_records_cancellation() -> None:
    started = asyncio.Event()

    class BlockingScript(ScriptedModel):
        async def extract(self, context: ModelContext) -> str:
            started.set()
            await asyncio.sleep(10)
            return "{}"

    async def scenario() -> None:
        agent = session(BlockingScript((), ()))
        task = asyncio.create_task(agent.advance("complete"))
        await started.wait()
        with pytest.raises(AgentError) as error:
            await agent.advance("parallel")
        assert error.value.code == "RUN_BUSY"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert_failure(agent.result(), "CANCELLED")

    asyncio.run(scenario())


def test_expired_quotes_are_not_returned() -> None:
    bundle = load_demo()
    model = script(
        actions=(search_action(bundle.demo.request), '{"kind":"finish","candidates":[]}')
    )
    agent = AgentSession(
        model,
        bundle.catalog,
        PolicyReference(policy_id=bundle.policy.policy_id, version=bundle.policy.version),
        as_of=bundle.catalog.flights[0].expires_at,
    )
    assert asyncio.run(agent.advance("complete")).status == "NO_RESULTS"


def test_tool_schemas_are_closed_and_read_only() -> None:
    schemas = tool_schemas()
    assert set(schemas) == {"search_flights", "search_hotels"}
    assert all(schema["additionalProperties"] is False for schema in schemas.values())


@pytest.mark.parametrize(
    "limits",
    [
        {"model_calls": 5},
        {"tool_calls": 9},
        {"model_calls": True},
        {"timeout_seconds": 0},
        {"timeout_seconds": 61},
        {"timeout_seconds": float("nan")},
    ],
)
def test_limits_cannot_exceed_design_bounds(limits: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Limits.model_validate(limits)


def test_sessions_are_isolated() -> None:
    first, first_messages = make_demo("clarification")
    second, second_messages = make_demo("complete")

    async def scenario() -> None:
        pending = await first.advance(first_messages[0])
        completed = await second.advance(second_messages[0])
        assert pending.run_id != completed.run_id
        assert first.result().status == "NEEDS_INPUT"
        assert first.result().draft.return_date is None

    asyncio.run(scenario())


def test_catalog_is_unchanged_by_agent() -> None:
    agent = session()
    before = agent.tools.catalog.model_dump_json()
    result = asyncio.run(agent.advance("complete"))
    assert result.status == "CANDIDATES_READY"
    assert Catalog.model_validate_json(before) == agent.tools.catalog


@pytest.mark.parametrize("value", [1799712000, 1799712000.0, "2027-01-12T00:00:00Z", True])
def test_model_and_tool_dates_require_iso_calendar_dates(value: object) -> None:
    result = run(script(extraction=json.dumps({"departure_date": value})))
    assert_failure(result, "INVALID_EXTRACTION")
    action = one_call(arguments={"origin": "BJS", "destination": "SHA", "travel_date": value})
    assert_failure(run(script(actions=(action,))), "INVALID_TOOL_ARGUMENTS")


def test_hotel_query_is_forbidden_when_not_requested() -> None:
    request = TripRequest.model_validate(
        {**load_demo().demo.request.model_dump(), "needs_hotel": False}
    )
    action = one_call(
        name="search_hotels",
        arguments={"city": "SHA", "check_in": "2027-01-12", "check_out": "2027-01-14"},
    )
    assert_failure(
        run(script(extraction=request.model_dump_json(), actions=(action,))), "TOOL_OUT_OF_SCOPE"
    )


def test_partial_empty_search_can_end_with_no_results() -> None:
    bundle = load_demo()
    agent = session(
        script(actions=(search_action(bundle.demo.request), '{"kind":"finish","candidates":[]}'))
    )
    agent.tools = ReadOnlyTools(Catalog(flights=bundle.catalog.flights, hotels=()))
    result = asyncio.run(agent.advance("complete"))
    assert result.status == "NO_RESULTS"
    assert result.usage.tool_calls == 3


def test_total_message_characters_are_bounded() -> None:
    message = "x" * 4000
    model = ScriptedModel(tuple(ExtractionStep(message, "{}") for _ in range(5)), ())

    async def scenario() -> None:
        agent = session(model)
        for _ in range(4):
            await agent.advance(message)
        with pytest.raises(AgentError) as error:
            await agent.advance("x")
        assert error.value.code == "CONTEXT_LIMIT"
        assert agent.result().revision == 4

    asyncio.run(scenario())


def test_large_tool_output_fails_explicitly() -> None:
    bundle = load_demo()
    base = bundle.catalog.flights[0].model_dump()
    payload = bundle.catalog.model_dump()
    payload["flights"] = [{**base, "quote_id": f"quote-{index}"} for index in range(51)]
    agent = session()
    agent.tools = ReadOnlyTools(Catalog.model_validate(payload))
    result = asyncio.run(agent.advance("complete"))
    assert_failure(result, "TOOL_OUTPUT_LIMIT")
    record = result.tool_executions[0]
    assert record.outcome == "failed"
    assert record.error_code == "TOOL_OUTPUT_LIMIT"
    assert record.quote_ids == ()


def test_rejected_tool_arguments_are_not_recorded_or_executed() -> None:
    secret = "private-query-value"
    action = one_call(arguments={"origin": secret, "extra": secret})
    result = run(script(actions=(action,)))
    assert_failure(result, "INVALID_TOOL_ARGUMENTS")
    assert result.usage.tool_calls == 0
    assert len(result.tool_executions) == 1
    record = result.tool_executions[0]
    assert record.outcome == "rejected"
    assert record.arguments == {}
    assert record.error_code == "INVALID_TOOL_ARGUMENTS"
    assert secret not in record.model_dump_json()


def test_unknown_tool_name_is_redacted_in_diagnostics() -> None:
    result = run(script(actions=(one_call(name="private-tool-name"),)))
    assert_failure(result, "UNKNOWN_TOOL")
    record = result.tool_executions[0]
    assert record.name == "unknown"
    assert record.outcome == "rejected"
    assert "private-tool-name" not in record.model_dump_json()


def test_partial_tool_failure_retains_previous_success() -> None:
    class FailSecondTool(ReadOnlyTools):
        async def execute(
            self, call: ToolCall, request: TripRequest, *, as_of: datetime
        ) -> ToolObservation:
            if call.arguments.get("origin") == request.destination:
                raise AgentError("TOOL_UNAVAILABLE", "private failure detail")
            return await super().execute(call, request, as_of=as_of)

    agent = session()
    agent.tools = FailSecondTool(load_demo().catalog)
    result = asyncio.run(agent.advance("complete"))
    assert_failure(result, "TOOL_UNAVAILABLE")
    assert result.usage.tool_calls == 2
    assert [record.outcome for record in result.tool_executions] == ["ok", "failed"]
    assert result.tool_executions[0].quote_ids
    assert result.tool_executions[1].error_code == "TOOL_UNAVAILABLE"
    assert all("private failure detail" not in r.model_dump_json() for r in result.tool_executions)


def test_tool_cancellation_is_recorded_and_propagated() -> None:
    started = asyncio.Event()

    class BlockingTools(ReadOnlyTools):
        async def execute(
            self, call: ToolCall, request: TripRequest, *, as_of: datetime
        ) -> ToolObservation:
            started.set()
            await asyncio.sleep(10)
            return await super().execute(call, request, as_of=as_of)

    async def scenario() -> None:
        agent = session()
        agent.tools = BlockingTools(load_demo().catalog)
        task = asyncio.create_task(agent.advance("complete"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        result = agent.result()
        assert_failure(result, "CANCELLED")
        assert len(result.tool_executions) == result.usage.tool_calls == 1
        assert result.tool_executions[0].outcome == "cancelled"
        assert result.tool_executions[0].error_code == "CANCELLED"
        assert result.tool_executions[0].elapsed_ms >= 0

    asyncio.run(scenario())
