import asyncio
import json
from datetime import datetime
from time import perf_counter
from typing import Literal, TypedDict
from uuid import uuid4
from zoneinfo import ZoneInfo

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context
from pydantic import ValidationError

from .agent_models import (
    ActionResponse,
    AgentError,
    AgentFailure,
    CandidateAssessment,
    FinishAction,
    Limits,
    ModelContext,
    RunEvent,
    RunResult,
    RunState,
    SelectedCandidate,
    ToolAction,
    ToolCall,
    ToolExecutionRecord,
    TransientModelError,
    TripDraft,
    Usage,
    UserMessage,
    UserSelection,
)
from .compliance import UnknownQuoteError, price_selection
from .guidance import assess_candidate, verified_citations
from .knowledge import CitationReference, PolicyKnowledge, PolicyRetriever
from .models import (
    CandidateSelection,
    Catalog,
    ComplianceStatus,
    PolicyReference,
    PricedPlan,
    TripRequest,
)
from .scripted_model import ModelAdapter
from .tools import ReadOnlyTools, tool_schemas

QUESTIONS = {
    "origin": "Which city are you departing from: BJS, SHA or CAN?",
    "destination": "Which city are you travelling to: BJS, SHA or CAN?",
    "departure_date": "What is your departure date (YYYY-MM-DD)?",
    "return_date": "What is your return date (YYYY-MM-DD)?",
    "needs_hotel": "Do you need a hotel? Please explicitly say yes or no.",
}


class GraphState(TypedDict):
    run: RunState


class AgentSession:
    """One in-memory, single-flight session. No durable recovery, approvals or writes."""

    def __init__(
        self,
        model: ModelAdapter,
        catalog: Catalog,
        policy: PolicyReference,
        *,
        as_of: datetime,
        limits: Limits | None = None,
        knowledge: PolicyKnowledge | None = None,
    ) -> None:
        if as_of.tzinfo is None or as_of.utcoffset() is None:
            raise AgentError("INVALID_TIME", "as_of must include a timezone.")
        if model.mode not in ("offline_scripted", "azure_openai", "true_sota"):
            raise AgentError("UNSUPPORTED_MODE", "An explicit supported model mode is required.")
        self.model = model
        self.knowledge = knowledge
        self.tools = ReadOnlyTools(
            catalog, retriever=PolicyRetriever(knowledge, policy) if knowledge is not None else None
        )
        self.policy = policy
        self.as_of = as_of
        self.limits = limits if limits is not None else Limits()
        self._lock = asyncio.Lock()
        self._current = RunState(
            run_id=uuid4().hex, revision=0, status="NEW", draft=TripDraft(), mode=model.mode
        )
        graph = StateGraph(GraphState)
        graph.add_node("extract", self._extract)
        graph.add_node("decide", self._decide)
        graph.add_node("tools", self._tools)
        graph.add_node("finish", self._finish)
        graph.add_edge(START, "extract")
        graph.add_conditional_edges("extract", self._after_extract)
        graph.add_conditional_edges("decide", self._after_decide)
        graph.add_edge("tools", "decide")
        graph.add_edge("finish", END)
        self._graph = graph.compile()

    def result(self) -> RunResult:
        return RunResult.model_validate(
            self._current.model_dump(exclude={"messages", "observations", "action"})
        )

    def _save(self, run: RunState, **updates: object) -> GraphState:
        self._current = RunState.model_validate({**run.model_dump(), **updates})
        return {"run": self._current}

    def _event(self, run: RunState, node: str, detail: str) -> tuple[RunEvent, ...]:
        return (*run.events, RunEvent(node=node, detail=detail))

    def _context(self, run: RunState) -> ModelContext:
        return ModelContext(
            run_id=run.run_id,
            messages=run.messages,
            draft=run.draft,
            request=run.request,
            as_of=self.as_of,
            observations=run.observations,
            tool_schemas_json=json.dumps(tool_schemas(include_policy=self.knowledge is not None)),
        )

    async def advance(self, message: str) -> RunResult:
        if self._lock.locked():
            raise AgentError("RUN_BUSY", "This session is already processing a message.")
        async with self._lock:
            if self._current.status not in ("NEW", "NEEDS_INPUT"):
                raise AgentError("INVALID_STATE", "Only new or waiting sessions accept messages.")
            try:
                user_message = UserMessage(text=message)
            except ValidationError as error:
                raise AgentError(
                    "INVALID_MESSAGE", "Message must contain 1 to 4000 characters."
                ) from error
            if not message.strip():
                raise AgentError("INVALID_MESSAGE", "Message cannot be whitespace.")
            messages = (*self._current.messages, user_message)
            if len(messages) > 8 or sum(len(item.text) for item in messages) > 16000:
                raise AgentError("CONTEXT_LIMIT", "Session message or character limit exceeded.")
            state = self._save(
                self._current,
                status="RUNNING",
                revision=self._current.revision + 1,
                messages=messages,
                questions=(),
                candidates=(),
                assessments=(),
                recommended_candidate_id=None,
                selected=None,
                observations=(),
                action=None,
                request=None,
                usage=Usage(),
                tool_executions=(),
                error=None,
            )
            try:
                # Disable external tracing even if the host has tracing environment variables set.
                with tracing_context(enabled=False):
                    async with asyncio.timeout(self.limits.timeout_seconds):
                        await self._graph.ainvoke(state, config={"recursion_limit": 32})
            except TimeoutError:
                self._fail("DEADLINE_EXCEEDED", "The active turn exceeded its time budget.")
            except AgentError as error:
                self._fail(error.code, str(error))
            except asyncio.CancelledError:
                self._fail("CANCELLED", "The caller cancelled this turn.")
                raise
            return self.result()

    def _fail(self, code: str, message: str) -> None:
        self._save(
            self._current,
            status="FAILED",
            candidates=(),
            assessments=(),
            recommended_candidate_id=None,
            selected=None,
            error=AgentFailure(code=code, message=message),
            tool_executions=tuple(
                ToolExecutionRecord.model_validate(
                    {
                        **record.model_dump(),
                        "outcome": "cancelled" if code == "CANCELLED" else "failed",
                        "error_code": code,
                    }
                )
                if record.outcome == "running"
                else record
                for record in self._current.tool_executions
            ),
            events=self._event(self._current, "error", code),
        )

    async def _model_call(self, phase: Literal["extract", "decide"]) -> str:
        for attempt in range(2):
            run = self._current
            if run.usage.model_calls >= self.limits.model_calls:
                raise AgentError("MODEL_CALL_LIMIT", "Model request budget exhausted.")
            self._save(
                run,
                usage=Usage(model_calls=run.usage.model_calls + 1, tool_calls=run.usage.tool_calls),
                events=self._event(run, phase, "model_request"),
            )
            try:
                context = self._context(self._current)
                response = (
                    await self.model.extract(context)
                    if phase == "extract"
                    else await self.model.decide(context)
                )
            except TransientModelError as error:
                if attempt == 1:
                    raise AgentError(
                        "MODEL_UNAVAILABLE", "Model failed after one retry."
                    ) from error
                self._save(
                    self._current,
                    events=self._event(self._current, phase, "transient_failure_retry"),
                )
                continue
            if len(response) > 16000:
                raise AgentError("MODEL_OUTPUT_LIMIT", "Model response exceeds 16000 characters.")
            return response
        raise AgentError("MODEL_UNAVAILABLE", "Model did not produce a response.")

    async def _extract(self, state: GraphState) -> GraphState:
        response = await self._model_call("extract")
        run = self._current
        try:
            patch = TripDraft.model_validate_json(response)
        except ValidationError as error:
            raise AgentError(
                "INVALID_EXTRACTION", "Extraction does not match the trip schema."
            ) from error
        draft = TripDraft.model_validate(
            {**run.draft.model_dump(), **patch.model_dump(exclude_unset=True)}
        )
        missing = tuple(
            question for field, question in QUESTIONS.items() if getattr(draft, field) is None
        )
        if missing:
            return self._save(run, draft=draft, status="NEEDS_INPUT", questions=missing)
        try:
            request = TripRequest.model_validate(draft.model_dump())
        except ValidationError:
            return self._save(
                run,
                draft=draft,
                status="NEEDS_INPUT",
                questions=(
                    "Please correct the itinerary: different cities, return on/after departure, "
                    "and at least one night when a hotel is needed.",
                ),
                events=self._event(run, "extract", "invalid_itinerary_needs_correction"),
            )
        if request.departure_date < self.as_of.astimezone(ZoneInfo("Asia/Shanghai")).date():
            return self._save(
                run,
                draft=draft,
                status="NEEDS_INPUT",
                questions=("Departure is in the past. Please provide new travel dates.",),
                events=self._event(run, "extract", "past_departure_needs_correction"),
            )
        return self._save(run, draft=draft, request=request)

    def _after_extract(self, state: GraphState) -> Literal["decide", "__end__"]:
        return "decide" if state["run"].status == "RUNNING" else "__end__"

    async def _decide(self, state: GraphState) -> GraphState:
        response = await self._model_call("decide")
        try:
            action = ActionResponse.model_validate_json(response).root
        except ValidationError as error:
            raise AgentError(
                "INVALID_ACTION", "Action must match the tools/finish schema."
            ) from error
        return self._save(self._current, action=action)

    def _after_decide(self, state: GraphState) -> Literal["tools", "finish"]:
        return "tools" if isinstance(state["run"].action, ToolAction) else "finish"

    def _tool_record(
        self, call: ToolCall, *, outcome: Literal["running", "rejected"], **details: object
    ) -> ToolExecutionRecord:
        return ToolExecutionRecord.model_validate(
            {
                "turn": self._current.revision,
                "call_id": call.call_id,
                "name": call.name
                if call.name in ("search_flights", "search_hotels", "retrieve_policy")
                else "unknown",
                "outcome": outcome,
                **details,
            }
        )

    def _update_tool_record(self, **updates: object) -> None:
        run = self._current
        record = ToolExecutionRecord.model_validate(
            {**run.tool_executions[-1].model_dump(), **updates}
        )
        self._save(run, tool_executions=(*run.tool_executions[:-1], record))

    async def _tools(self, state: GraphState) -> GraphState:
        run = state["run"]
        action, request = run.action, run.request
        if not isinstance(action, ToolAction) or request is None:
            raise AgentError(
                "INVALID_STATE", "Tool execution requires an action and complete trip."
            )
        if run.usage.tool_calls + len(action.calls) > self.limits.tool_calls:
            raise AgentError("TOOL_CALL_LIMIT", "Tool batch exceeds remaining request budget.")
        seen = {observation.call_id for observation in run.observations}
        for call in action.calls:
            started = perf_counter()
            try:
                if call.call_id in seen:
                    raise AgentError(
                        "DUPLICATE_CALL_ID", "Each tool invocation needs a unique call ID."
                    )
                seen.add(call.call_id)
                self.tools.validate(call, request)
            except AgentError as error:
                record = self._tool_record(
                    call,
                    outcome="rejected",
                    error_code=error.code,
                    elapsed_ms=round((perf_counter() - started) * 1000, 3),
                )
                self._save(self._current, tool_executions=(*self._current.tool_executions, record))
                raise
        for call in action.calls:
            run = self._current
            record = self._tool_record(
                call,
                outcome="running",
                arguments=self.tools.diagnostic_arguments(call, request),
            )
            self._save(
                run,
                usage=Usage(model_calls=run.usage.model_calls, tool_calls=run.usage.tool_calls + 1),
                events=self._event(run, "tools", f"{call.call_id}:{call.name}"),
                tool_executions=(*run.tool_executions, record),
            )
            started = perf_counter()
            try:
                observation = await self.tools.execute(call, request, as_of=self.as_of)
                if len(observation.quotes) > 50 or len(observation.evidence) > 6:
                    raise AgentError(
                        "TOOL_OUTPUT_LIMIT", "Tool result exceeds its quote/evidence limit."
                    )
                self._update_tool_record(
                    outcome="ok",
                    scope=observation.scope,
                    quote_ids=tuple(quote.quote_id for quote in observation.quotes),
                    citations=tuple(
                        CitationReference(
                            policy_id=item.policy_id, version=item.version, clause_id=item.clause_id
                        )
                        for item in observation.evidence
                    ),
                    retrieval_status=observation.retrieval_status,
                )
            finally:
                self._update_tool_record(elapsed_ms=round((perf_counter() - started) * 1000, 3))
            run = self._current
            self._save(run, observations=(*run.observations, observation))
        return {"run": self._current}

    async def _finish(self, state: GraphState) -> GraphState:
        run = state["run"]
        action, request = run.action, run.request
        if not isinstance(action, FinishAction) or request is None:
            raise AgentError("INVALID_STATE", "Finish requires candidates and a complete trip.")
        if self.knowledge is None and action.citations:
            raise AgentError("POLICY_DISABLED", "Citations require the policy guidance workflow.")
        scopes = {"outbound", "return"}
        if request.needs_hotel:
            scopes.add("hotel")
        observed = {item.scope for item in run.observations}
        if not scopes.issubset(observed):
            raise AgentError("INCOMPLETE_SEARCH", "Search every required trip component first.")
        found = {
            scope: {
                quote.quote_id
                for observation in run.observations
                if observation.scope == scope
                for quote in observation.quotes
            }
            for scope in scopes
        }
        if not action.candidates:
            if self.knowledge is not None and action.citations:
                verified_citations(
                    action.citations,
                    run.observations,
                    PolicyRetriever(self.knowledge, self.policy),
                    request,
                    as_of=self.as_of,
                )
            if all(found.values()):
                raise AgentError(
                    "INVALID_FINISH", "Search returned options; cannot claim no results."
                )
            return self._save(
                run,
                status="NO_RESULTS",
                events=self._event(run, "finish", "no_matching_quotes"),
            )
        plans: list[PricedPlan] = []
        selections: list[CandidateSelection] = []
        unique: set[tuple[str, str, str | None]] = set()
        for candidate in action.candidates:
            key = (
                candidate.outbound_quote_id,
                candidate.return_quote_id,
                candidate.hotel_quote_id,
            )
            valid = (
                candidate.outbound_quote_id in found["outbound"]
                and candidate.return_quote_id in found["return"]
                and (
                    candidate.hotel_quote_id in found["hotel"]
                    if request.needs_hotel
                    else candidate.hotel_quote_id is None
                )
            )
            if not valid or key in unique:
                raise AgentError(
                    "INVALID_CANDIDATE",
                    "Candidates must be unique and use scoped retrieved quote IDs.",
                )
            unique.add(key)
            selection = CandidateSelection(**candidate.model_dump(), policy=self.policy)
            selections.append(selection)
            plans.append(price_selection(selection, self.tools.catalog))
        if self.knowledge is not None:
            return self._recommend(run, tuple(selections))
        return self._save(
            run,
            status="CANDIDATES_READY",
            candidates=tuple(plans),
            events=self._event(run, "finish", "priced_candidates_not_approved"),
        )

    def _recommend(self, run: RunState, selections: tuple[CandidateSelection, ...]) -> GraphState:
        if (
            self.knowledge is None
            or run.request is None
            or not isinstance(run.action, FinishAction)
        ):
            raise AgentError("INVALID_STATE", "Policy guidance requires a complete candidate run.")
        retriever = PolicyRetriever(self.knowledge, self.policy)
        citations = verified_citations(
            run.action.citations, run.observations, retriever, run.request, as_of=self.as_of
        )
        assessments = tuple(
            assess_candidate(
                f"candidate-{index}",
                selection,
                run.request,
                self.tools.catalog,
                retriever,
                citations,
                as_of=self.as_of,
            )
            for index, selection in enumerate(selections, start=1)
        )
        eligible = sorted(
            (item for item in assessments if item.evaluation.status == ComplianceStatus.COMPLIANT),
            key=lambda item: (item.evaluation.plan.total_cents, item.candidate_id),
        )
        status = (
            "AWAITING_SELECTION"
            if eligible
            else "POLICY_UNCONFIRMED"
            if any(item.evaluation.status == ComplianceStatus.UNKNOWN for item in assessments)
            else "NO_COMPLIANT_OPTION"
        )
        return self._save(
            run,
            status=status,
            assessments=assessments,
            candidates=tuple(item.evaluation.plan for item in eligible),
            recommended_candidate_id=eligible[0].candidate_id if eligible else None,
            events=self._event(run, "finish", "grounded_guidance_not_approval"),
        )

    async def select(self, candidate_id: str, *, revision: int, as_of: datetime) -> RunResult:
        if self._lock.locked():
            raise AgentError("RUN_BUSY", "This session is already processing a request.")
        async with self._lock:
            run = self._current
            if (
                run.status != "AWAITING_SELECTION"
                or run.request is None
                or self.knowledge is None
                or not isinstance(run.action, FinishAction)
            ):
                raise AgentError("INVALID_STATE", "Only grounded recommendations can be selected.")
            try:
                choice = UserSelection(candidate_id=candidate_id, revision=revision)
            except ValidationError as error:
                raise AgentError(
                    "INVALID_SELECTION", "Selection ID or revision is invalid."
                ) from error
            if choice.revision != run.revision:
                raise AgentError(
                    "STALE_REVISION", "Selection must reference the current run revision."
                )
            if as_of.tzinfo is None or as_of.utcoffset() is None or as_of < self.as_of:
                raise AgentError(
                    "INVALID_TIME", "Selection time must be aware and not precede the run."
                )
            candidate = next(
                (item for item in run.assessments if item.candidate_id == choice.candidate_id), None
            )
            if candidate is None or candidate.evaluation.status != ComplianceStatus.COMPLIANT:
                raise AgentError("INVALID_SELECTION", "Candidate is unknown or not eligible.")
            fresh = self._recheck(candidate, run, as_of=as_of)
            self._save(
                run,
                status="SELECTED",
                revision=run.revision + 1,
                selected=SelectedCandidate(
                    candidate_id=fresh.candidate_id,
                    selection=fresh.selection,
                    plan=fresh.evaluation.plan,
                    selected_at=as_of,
                ),
                events=self._event(run, "selection", "user_selected_not_approved"),
            )
            return self.result()

    def _recheck(
        self, candidate: CandidateAssessment, run: RunState, *, as_of: datetime
    ) -> CandidateAssessment:
        if (
            self.knowledge is None
            or run.request is None
            or not isinstance(run.action, FinishAction)
        ):
            raise AgentError("INVALID_STATE", "Selection recheck requires policy context.")
        if (candidate.selection.policy.policy_id, candidate.selection.policy.version) != (
            self.policy.policy_id,
            self.policy.version,
        ):
            raise AgentError("STALE_CANDIDATE", "The active policy reference has changed.")
        retriever = PolicyRetriever(self.knowledge, self.policy)
        citations = verified_citations(
            run.action.citations, run.observations, retriever, run.request, as_of=as_of
        )
        try:
            fresh = assess_candidate(
                candidate.candidate_id,
                candidate.selection,
                run.request,
                self.tools.catalog,
                retriever,
                citations,
                as_of=as_of,
            )
        except UnknownQuoteError as error:
            raise AgentError("STALE_CANDIDATE", "A selected quote no longer exists.") from error
        if (
            fresh.evaluation.status != ComplianceStatus.COMPLIANT
            or fresh.evaluation.plan != candidate.evaluation.plan
            or fresh.citations != candidate.citations
        ):
            raise AgentError(
                "STALE_CANDIDATE", "Quotes or policy evidence changed or expired; create a new run."
            )
        return fresh
