import argparse
import asyncio
import hashlib
import math
import statistics
import subprocess
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal, Self

from pydantic import Field, StrictBool, ValidationError, model_validator

from .agent import AgentSession
from .agent_demo import search_action
from .agent_models import (
    CandidateIds,
    FinishAction,
    RunResult,
    RunStatus,
    ToolAction,
    ToolCall,
    ToolExecutionRecord,
    TripDraft,
    Usage,
)
from .azure_model import AzureChatModel, AzureSettings
from .fixtures import load_demo
from .guidance_demo import POLICY_QUERY
from .knowledge import CitationReference, PolicyKnowledge, document_from_policy
from .model_runtime import CallRecord, CostLimits, prompt_versions
from .models import (
    CandidateSelection,
    ComplianceStatus,
    Contract,
    FixtureBundle,
    Identifier,
    PolicyReference,
    PricedPlan,
    RuleStatus,
    TripRequest,
)
from .scripted_model import ExtractionStep, ScriptedModel
from .truesota_model import TrueSotaModel, TrueSotaSettings

FixtureKind = Literal[
    "normal",
    "clarification",
    "hotel-clarification",
    "no-quotes",
    "missing-policy",
    "over-budget",
    "no-hotel",
]
DatasetName = Literal["travel-v1", "hotel-intent-v1"]
DATASET_FILES: dict[DatasetName, str] = {
    "travel-v1": "evaluation-v1.json",
    "hotel-intent-v1": "hotel-intent-v1.json",
}


class EvaluationCase(Contract):
    case_id: Identifier
    split: Literal["dev", "holdout"]
    category: Identifier
    fixture: FixtureKind
    messages: Annotated[tuple[str, ...], Field(min_length=1, max_length=8)]
    expected_statuses: Annotated[tuple[RunStatus, ...], Field(min_length=1, max_length=8)]
    expected_hotel: StrictBool = True
    # Omit the new optional label to preserve the original dataset's normalized hash.
    expected_hotel_by_turn: (
        Annotated[tuple[StrictBool | None, ...], Field(min_length=1, max_length=8)] | None
    ) = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def hotel_labels_match_turns(self) -> Self:
        if self.expected_hotel_by_turn is not None and (
            len(self.expected_hotel_by_turn) != len(self.messages)
        ):
            raise ValueError("Hotel intent labels must match the number of messages.")
        return self


class EvaluationDataset(Contract):
    version: Identifier
    expected_trip: TripRequest
    cases: Annotated[tuple[EvaluationCase, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def unique_cases(self) -> Self:
        ids = [case.case_id for case in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("Evaluation case IDs must be unique.")
        return self


class CheckSnapshot(Contract):
    rule_id: str
    status: RuleStatus
    actual: str
    expected: str
    evidence: CitationReference | None


class CandidateSnapshot(Contract):
    candidate_id: Identifier
    selection: CandidateSelection
    plan: PricedPlan
    status: ComplianceStatus
    checks: tuple[CheckSnapshot, ...]
    citations: tuple[CitationReference, ...]
    missing_clauses: tuple[str, ...]


class TurnSnapshot(Contract):
    turn: int
    status: RunStatus
    draft: TripDraft
    request: TripRequest | None
    error_code: str | None
    usage: Usage
    tool_executions: tuple[ToolExecutionRecord, ...]
    assessments: tuple[CandidateSnapshot, ...]
    eligible_candidate_ids: tuple[Identifier, ...]
    recommended_candidate_id: Identifier | None


class CaseOutcome(Contract):
    case_id: str
    split: str
    category: str
    passed: bool
    failures: tuple[str, ...]
    expected_statuses: tuple[RunStatus, ...]
    actual_statuses: tuple[RunStatus, ...]
    actual_request: TripRequest | None
    elapsed_ms: float
    model_requests: int
    tool_calls: int
    calls: tuple[CallRecord, ...]
    turns: tuple[TurnSnapshot, ...]


EvaluationMode = Literal[
    "offline_fixture", "azure_mock", "azure_openai", "true_sota_mock", "true_sota"
]


class EvaluationReport(Contract):
    schema_version: Literal["2"]
    dataset_version: str
    dataset_sha256: str
    mode: EvaluationMode
    requested_model: str | None = None
    model_quality_evaluated: bool
    task_success_rate: float | None
    fixture_match_rate: float | None
    generated_at: datetime
    package_version: str
    code_sha256: str
    git_commit: str | None
    git_dirty: bool | None
    prompt_hashes: dict[str, str]
    case_count: int
    passed: int
    failure_counts: dict[str, int]
    latency_p50_ms: float
    latency_p95_ms: float
    provider_requests: int
    cost_limits: CostLimits | None
    max_input_bytes: int | None
    max_completion_tokens: int | None
    observed_input_tokens: int | None
    observed_output_tokens: int | None
    unknown_usage_requests: int
    estimated_known_cost_usd: Decimal | None
    accounted_cost_usd: Decimal | None
    cases: tuple[CaseOutcome, ...]


def load_dataset(name: DatasetName = "travel-v1") -> EvaluationDataset:
    try:
        filename = DATASET_FILES[name]
    except KeyError:
        raise ValueError("Unknown evaluation dataset.") from None
    return EvaluationDataset.model_validate_json(
        files("travel_policy_agent").joinpath(f"data/{filename}").read_text("utf-8")
    )


def select_cases(
    dataset: EvaluationDataset,
    *,
    split: Literal["dev", "holdout", "all"] = "dev",
    limit: int | None = None,
    case_id: str | None = None,
) -> tuple[EvaluationCase, ...]:
    if limit is not None and limit < 1:
        raise ValueError("Evaluation limit must be positive.")
    if case_id is not None and limit is not None:
        raise ValueError("--case-id cannot be combined with --limit.")
    cases = tuple(case for case in dataset.cases if split == "all" or case.split == split)
    if case_id is not None:
        cases = tuple(case for case in cases if case.case_id == case_id)
    if limit is not None:
        cases = cases[:limit]
    if not cases:
        raise ValueError("No evaluation cases match the selected split and case ID.")
    return cases


def _turn_snapshot(turn: RunResult) -> TurnSnapshot:
    return TurnSnapshot(
        turn=turn.revision,
        status=turn.status,
        draft=turn.draft,
        request=turn.request,
        error_code=turn.error.code if turn.error else None,
        usage=turn.usage,
        tool_executions=turn.tool_executions,
        assessments=tuple(
            CandidateSnapshot(
                candidate_id=item.candidate_id,
                selection=item.selection,
                plan=item.evaluation.plan,
                status=item.evaluation.status,
                checks=tuple(
                    CheckSnapshot(
                        rule_id=check.rule_id,
                        status=check.status,
                        actual=check.actual,
                        expected=check.expected,
                        evidence=CitationReference(
                            policy_id=check.evidence.policy_id,
                            version=check.evidence.version,
                            clause_id=check.evidence.clause_id,
                        )
                        if check.evidence
                        else None,
                    )
                    for check in item.evaluation.checks
                ),
                citations=tuple(
                    CitationReference(
                        policy_id=citation.policy_id,
                        version=citation.version,
                        clause_id=citation.clause_id,
                    )
                    for citation in item.citations
                ),
                missing_clauses=item.missing_clauses,
            )
            for item in turn.assessments
        ),
        eligible_candidate_ids=tuple(
            item.candidate_id
            for item in turn.assessments
            if item.evaluation.status == ComplianceStatus.COMPLIANT
        ),
        recommended_candidate_id=turn.recommended_candidate_id,
    )


def _fixture(case: EvaluationCase) -> tuple[FixtureBundle, PolicyKnowledge]:
    bundle = load_demo()
    if case.fixture == "no-quotes":
        catalog = {**bundle.catalog.model_dump(), "flights": ()}
        bundle = FixtureBundle.model_validate({**bundle.model_dump(), "catalog": catalog})
    elif case.fixture == "over-budget":
        flights = [
            {**quote.model_dump(), "price_cents": 100001} for quote in bundle.catalog.flights
        ]
        catalog = {**bundle.catalog.model_dump(), "flights": flights}
        bundle = FixtureBundle.model_validate({**bundle.model_dump(), "catalog": catalog})
    knowledge = PolicyKnowledge(
        employee=bundle.demo.employee,
        rules=bundle.policy,
        documents=()
        if case.fixture == "missing-policy"
        else (document_from_policy(bundle.policy),),
    )
    return bundle, knowledge


def _offline_model(
    case: EvaluationCase, bundle: FixtureBundle, knowledge: PolicyKnowledge
) -> ScriptedModel:
    """Fixture responses exercise the scorer, not natural-language comprehension."""
    request = TripRequest.model_validate(
        {**bundle.demo.request.model_dump(), "needs_hotel": case.fixture != "no-hotel"}
    )
    patches: tuple[str, ...]
    if case.fixture in ("clarification", "hotel-clarification"):
        if len(case.messages) != 2:
            raise ValueError("Clarification fixtures require exactly two messages.")
        missing = (
            {"return_date", "needs_hotel"} if case.fixture == "clarification" else {"needs_hotel"}
        )
        patches = (
            request.model_dump_json(exclude=missing),
            request.model_dump_json(include=missing),
        )
    else:
        if len(case.messages) != 1:
            raise ValueError("Single-turn fixtures require one message.")
        patches = (request.model_dump_json(),)
    search = ToolAction.model_validate_json(search_action(request))
    action = ToolAction(
        kind="tools",
        calls=(
            *search.calls,
            ToolCall(call_id="policy", name="retrieve_policy", arguments={"query": POLICY_QUERY}),
        ),
    )
    candidate = CandidateIds(
        outbound_quote_id=bundle.demo.selection.outbound_quote_id,
        return_quote_id=bundle.demo.selection.return_quote_id,
        hotel_quote_id=bundle.demo.selection.hotel_quote_id if request.needs_hotel else None,
    )
    citations = tuple(
        CitationReference(
            policy_id=clause.policy_id, version=clause.version, clause_id=clause.clause_id
        )
        for document in knowledge.documents
        for clause in document.clauses
    )
    finish = FinishAction(
        kind="finish",
        candidates=() if case.fixture == "no-quotes" else (candidate,),
        citations=citations,
    )
    return ScriptedModel(
        tuple(
            ExtractionStep(message, patch)
            for message, patch in zip(case.messages, patches, strict=True)
        ),
        (action.model_dump_json(), finish.model_dump_json()),
    )


def _code_identity() -> tuple[str, str | None, bool | None]:
    package = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*")):
        if path.is_file() and path.suffix in (".py", ".txt", ".json"):
            digest.update(str(path.relative_to(package)).encode())
            digest.update(path.read_bytes())
    root = package.parent.parent
    if not (root / ".git").exists():
        return digest.hexdigest(), None, None
    head = subprocess.run(
        ["git", "--no-pager", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "--no-pager", "-C", str(root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return digest.hexdigest(), head, bool(dirty)


async def evaluate_dataset(
    dataset: EvaluationDataset,
    *,
    split: Literal["dev", "holdout", "all"] = "dev",
    azure: AzureChatModel | None = None,
    provider: AzureChatModel | TrueSotaModel | None = None,
    limit: int | None = None,
    case_id: str | None = None,
) -> EvaluationReport:
    if azure is not None and provider is not None:
        raise ValueError("Pass only one provider; azure is a compatibility alias.")
    remote = provider if provider is not None else azure
    cases = select_cases(dataset, split=split, limit=limit, case_id=case_id)
    outcomes: list[CaseOutcome] = []
    initial_cost = remote.accounted_cost_usd if remote else Decimal(0)
    for case in cases:
        bundle, knowledge = _fixture(case)
        model = _offline_model(case, bundle, knowledge) if remote is None else remote
        agent = AgentSession(
            model,
            bundle.catalog,
            PolicyReference(policy_id=bundle.policy.policy_id, version=bundle.policy.version),
            knowledge=knowledge,
            as_of=bundle.demo.as_of,
        )
        start_record = len(remote.records) if remote else 0
        started = perf_counter()
        turns: list[RunResult] = []
        for message in case.messages:
            result = await agent.advance(message)
            turns.append(result)
            if result.status != "NEEDS_INPUT":
                break
        final = turns[-1]
        statuses = tuple(turn.status for turn in turns)
        expected = TripRequest.model_validate(
            {**dataset.expected_trip.model_dump(), "needs_hotel": case.expected_hotel}
        )
        failures = []
        if statuses != case.expected_statuses:
            failures.append("status_mismatch")
        if final.request != expected:
            failures.append("extraction_mismatch")
        if case.expected_hotel_by_turn is not None and (
            tuple(turn.draft.needs_hotel for turn in turns) != case.expected_hotel_by_turn
        ):
            failures.append("hotel_intent_mismatch")
        if final.error:
            failures.append(final.error.code)
        if final.status == "AWAITING_SELECTION" and (
            not final.candidates
            or not final.recommended_candidate_id
            or any(
                item.evaluation.status == "compliant" and not item.citations
                for item in final.assessments
            )
        ):
            failures.append("ungrounded_recommendation")
        outcomes.append(
            CaseOutcome(
                case_id=case.case_id,
                split=case.split,
                category=case.category,
                passed=not failures,
                failures=tuple(failures),
                expected_statuses=case.expected_statuses,
                actual_statuses=statuses,
                actual_request=final.request,
                elapsed_ms=round((perf_counter() - started) * 1000, 3),
                model_requests=sum(turn.usage.model_calls for turn in turns),
                tool_calls=sum(turn.usage.tool_calls for turn in turns),
                calls=tuple(remote.records[start_record:]) if remote else (),
                turns=tuple(_turn_snapshot(turn) for turn in turns),
            )
        )
    records = tuple(record for outcome in outcomes for record in outcome.calls)
    live = remote is not None and remote.transport is None
    report_mode: EvaluationMode = "offline_fixture"
    if isinstance(remote, TrueSotaModel):
        report_mode = "true_sota" if live else "true_sota_mock"
    elif remote is not None:
        report_mode = "azure_openai" if live else "azure_mock"
    code_hash, commit, dirty = _code_identity()
    failure_counts: dict[str, int] = {}
    for outcome in outcomes:
        for failure in outcome.failures:
            failure_counts[failure] = failure_counts.get(failure, 0) + 1
    latencies = sorted(outcome.elapsed_ms for outcome in outcomes)
    passed = sum(outcome.passed for outcome in outcomes)
    return EvaluationReport(
        schema_version="2",
        dataset_version=dataset.version,
        dataset_sha256=hashlib.sha256(dataset.model_dump_json().encode()).hexdigest(),
        mode=report_mode,
        requested_model=remote.settings.model if isinstance(remote, TrueSotaModel) else None,
        model_quality_evaluated=live and bool(records),
        task_success_rate=passed / len(outcomes) if live and records else None,
        fixture_match_rate=None if live else passed / len(outcomes),
        generated_at=datetime.now(UTC),
        package_version=version("travel-policy-agent"),
        code_sha256=code_hash,
        git_commit=commit,
        git_dirty=dirty,
        prompt_hashes=prompt_versions(),
        case_count=len(outcomes),
        passed=passed,
        failure_counts=failure_counts,
        latency_p50_ms=statistics.median(latencies),
        latency_p95_ms=latencies[math.ceil(len(latencies) * 0.95) - 1],
        provider_requests=len(records),
        cost_limits=remote.limits if remote else None,
        max_input_bytes=remote.settings.max_input_bytes if remote else None,
        max_completion_tokens=remote.settings.max_completion_tokens if remote else None,
        observed_input_tokens=sum(record.input_tokens or 0 for record in records)
        if remote
        else None,
        observed_output_tokens=sum(record.output_tokens or 0 for record in records)
        if remote
        else None,
        unknown_usage_requests=sum(record.input_tokens is None for record in records),
        estimated_known_cost_usd=sum(
            (
                record.estimated_cost_usd
                for record in records
                if record.estimated_cost_usd is not None
            ),
            Decimal(0),
        )
        if remote
        else None,
        accounted_cost_usd=remote.accounted_cost_usd - initial_cost if remote else None,
        cases=tuple(outcomes),
    )


def _decimal_argument(value: str) -> Decimal:
    try:
        return Decimal(value)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("Expected a decimal cost or token price.") from None


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic task evaluation; offline by default.")
    parser.add_argument(
        "--mode",
        choices=("offline_fixture", "azure_openai", "true_sota"),
        default="offline_fixture",
    )
    parser.add_argument("--split", choices=("dev", "holdout", "all"), default="dev")
    parser.add_argument("--dataset", choices=tuple(DATASET_FILES), default="travel-v1")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--case-id", help="Run exactly one case within the selected split; no --limit."
    )
    parser.add_argument("--allow-live", action="store_true")
    parser.add_argument("--max-requests", type=int)
    parser.add_argument("--max-cost-usd", type=_decimal_argument)
    parser.add_argument("--input-usd-per-million", type=_decimal_argument)
    parser.add_argument("--output-usd-per-million", type=_decimal_argument)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dataset = load_dataset(args.dataset)
    try:
        select_cases(dataset, split=args.split, limit=args.limit, case_id=args.case_id)
    except ValueError as error:
        parser.error(str(error))
    if args.output and (args.output.suffix != ".json" or args.output.exists()):
        parser.error(
            "Report path must be a new .json file; existing files will not be overwritten."
        )
    model: AzureChatModel | TrueSotaModel | None = None
    if args.mode != "offline_fixture":
        if not args.allow_live or any(
            value is None
            for value in (
                args.max_requests,
                args.max_cost_usd,
                args.input_usd_per_million,
                args.output_usd_per_million,
            )
        ):
            parser.error(
                "Live mode requires --allow-live, request/cost caps and both explicit token prices."
            )
        try:
            budget = CostLimits(
                max_requests=args.max_requests,
                max_cost_usd=args.max_cost_usd,
                input_usd_per_million=args.input_usd_per_million,
                output_usd_per_million=args.output_usd_per_million,
            )
            model = (
                TrueSotaModel(TrueSotaSettings.from_env(), budget, allow_live=True)
                if args.mode == "true_sota"
                else AzureChatModel(AzureSettings.from_env(), budget, allow_live=True)
            )
        except (ValueError, ValidationError) as error:
            parser.error(str(error))
    elif args.allow_live:
        parser.error("--allow-live is incompatible with offline mode.")
    report = asyncio.run(
        evaluate_dataset(
            dataset, split=args.split, provider=model, limit=args.limit, case_id=args.case_id
        )
    )
    rendered = report.model_dump_json(indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as destination:
            destination.write(rendered + "\n")
    else:
        print(rendered)
    if report.passed != report.case_count:
        raise SystemExit(1)
