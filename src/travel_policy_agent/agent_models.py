from datetime import date
from typing import Annotated, Literal

from pydantic import AwareDatetime, Field, JsonValue, RootModel, StrictBool

from .knowledge import CitationReference
from .models import (
    CandidateSelection,
    City,
    ComplianceResult,
    Contract,
    FlightQuote,
    HotelQuote,
    Identifier,
    PolicyEvidence,
    PricedPlan,
    TripRequest,
)

ModelMode = Literal["offline_scripted", "azure_openai", "true_sota"]


class TripDraft(Contract):
    origin: City | None = None
    destination: City | None = None
    departure_date: Annotated[date, Field(strict=True)] | None = None
    return_date: Annotated[date, Field(strict=True)] | None = None
    needs_hotel: StrictBool | None = None


class UserMessage(Contract):
    text: Annotated[str, Field(strict=True, min_length=1, max_length=4000)]


class ToolCall(Contract):
    call_id: Identifier
    name: Identifier
    arguments: dict[str, JsonValue]


class ToolAction(Contract):
    kind: Literal["tools"]
    calls: Annotated[tuple[ToolCall, ...], Field(min_length=1, max_length=8)]


class CandidateIds(Contract):
    outbound_quote_id: Identifier
    return_quote_id: Identifier
    hotel_quote_id: Identifier | None = None


class FinishAction(Contract):
    kind: Literal["finish"]
    candidates: Annotated[tuple[CandidateIds, ...], Field(max_length=10)]
    citations: Annotated[tuple[CitationReference, ...], Field(max_length=6)] = ()


Action = Annotated[ToolAction | FinishAction, Field(discriminator="kind")]


class ActionResponse(RootModel[Action]):
    pass


class ToolObservation(Contract):
    call_id: Identifier
    name: Literal["search_flights", "search_hotels", "retrieve_policy"]
    scope: Literal["outbound", "return", "hotel", "policy"]
    quotes: tuple[FlightQuote | HotelQuote, ...] = ()
    evidence: tuple[PolicyEvidence, ...] = ()
    retrieval_status: Literal["found", "no_match", "unavailable"] | None = None
    arguments: dict[str, JsonValue] = {}


class ToolExecutionRecord(Contract):
    turn: Annotated[int, Field(strict=True, ge=1)]
    call_id: Identifier
    name: Literal["search_flights", "search_hotels", "retrieve_policy", "unknown"]
    arguments: dict[str, JsonValue] = {}
    outcome: Literal["running", "ok", "rejected", "failed", "cancelled"]
    elapsed_ms: Annotated[float, Field(ge=0)] = 0
    error_code: str | None = None
    scope: Literal["outbound", "return", "hotel", "policy"] | None = None
    quote_ids: tuple[Identifier, ...] = ()
    citations: tuple[CitationReference, ...] = ()
    retrieval_status: Literal["found", "no_match", "unavailable"] | None = None


class ModelContext(Contract):
    run_id: Identifier | None = None
    messages: tuple[UserMessage, ...]
    draft: TripDraft
    request: TripRequest | None
    as_of: AwareDatetime
    observations: tuple[ToolObservation, ...]
    tool_schemas_json: str


class Limits(Contract):
    model_calls: Annotated[int, Field(strict=True, ge=1, le=4)] = 4
    tool_calls: Annotated[int, Field(strict=True, ge=1, le=8)] = 8
    timeout_seconds: Annotated[float, Field(gt=0, le=60, allow_inf_nan=False)] = 60


class Usage(Contract):
    model_calls: int = 0
    tool_calls: int = 0


class AgentFailure(Contract):
    code: str
    message: str
    retryable: Literal[False] = False


class AgentError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class TransientModelError(RuntimeError):
    """Provider-reported transient failure; eligible for one bounded retry."""


class RunEvent(Contract):
    node: str
    detail: str


class CandidateAssessment(Contract):
    candidate_id: Identifier
    selection: CandidateSelection
    evaluation: ComplianceResult
    citations: tuple[PolicyEvidence, ...]
    explanation: str
    missing_clauses: tuple[str, ...] = ()


class UserSelection(Contract):
    candidate_id: Identifier
    revision: Annotated[int, Field(strict=True, ge=1)]


class SelectedCandidate(Contract):
    candidate_id: Identifier
    selection: CandidateSelection
    plan: PricedPlan
    selected_at: AwareDatetime


RunStatus = Literal[
    "NEW",
    "RUNNING",
    "NEEDS_INPUT",
    "CANDIDATES_READY",
    "NO_RESULTS",
    "FAILED",
    "AWAITING_SELECTION",
    "SELECTED",
    "NO_COMPLIANT_OPTION",
    "POLICY_UNCONFIRMED",
]


class RunResult(Contract):
    run_id: Identifier
    revision: int
    mode: ModelMode = "offline_scripted"
    status: RunStatus
    draft: TripDraft
    request: TripRequest | None = None
    questions: tuple[str, ...] = ()
    candidates: tuple[PricedPlan, ...] = ()
    assessments: tuple[CandidateAssessment, ...] = ()
    recommended_candidate_id: Identifier | None = None
    selected: SelectedCandidate | None = None
    usage: Usage = Usage()
    tool_executions: tuple[ToolExecutionRecord, ...] = ()
    events: tuple[RunEvent, ...] = ()
    error: AgentFailure | None = None


class RunState(RunResult):
    messages: tuple[UserMessage, ...] = ()
    observations: tuple[ToolObservation, ...] = ()
    action: Action | None = None
