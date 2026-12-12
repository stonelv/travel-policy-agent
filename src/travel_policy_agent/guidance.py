from datetime import datetime

from .agent_models import AgentError, CandidateAssessment, ToolObservation
from .compliance import evaluate, summarize_checks
from .knowledge import CitationReference, PolicyRetriever
from .models import (
    CandidateSelection,
    Catalog,
    ComplianceResult,
    ComplianceStatus,
    PolicyEvidence,
    RuleCheck,
    RuleStatus,
    TripRequest,
)
from .policy import format_cents


def verified_citations(
    references: tuple[CitationReference, ...],
    observations: tuple[ToolObservation, ...],
    retriever: PolicyRetriever,
    request: TripRequest,
    *,
    as_of: datetime,
) -> dict[str, PolicyEvidence]:
    retrieved = {
        (item.policy_id, item.version, item.clause_id): item
        for observation in observations
        if observation.name == "retrieve_policy"
        for item in observation.evidence
    }
    document = retriever.document(request, as_of=as_of)
    verified: dict[str, PolicyEvidence] = {}
    seen: set[tuple[str, str, str]] = set()
    for reference in references:
        key = (reference.policy_id, reference.version, reference.clause_id)
        if key in seen or key not in retrieved:
            raise AgentError("INVALID_CITATION", "Citation is repeated or was not retrieved.")
        seen.add(key)
        evidence = retrieved[key]
        if (reference.policy_id, reference.version) != (
            retriever.reference.policy_id,
            retriever.reference.version,
        ):
            raise AgentError(
                "INVALID_CITATION", "Citation does not match the active policy version."
            )
        if document is None or retriever.knowledge.rules is None:
            continue
        if evidence not in document.clauses or not retriever.matches_rules(document, evidence):
            raise AgentError(
                "POLICY_EVIDENCE_MISMATCH",
                "Retrieved text, metadata or source differs from the versioned rule definitions.",
            )
        verified[reference.clause_id] = evidence
    return verified


def assess_candidate(
    candidate_id: str,
    selection: CandidateSelection,
    request: TripRequest,
    catalog: Catalog,
    retriever: PolicyRetriever,
    citations: dict[str, PolicyEvidence],
    *,
    as_of: datetime,
) -> CandidateAssessment:
    evaluation = evaluate(
        request,
        selection,
        catalog,
        retriever.knowledge.employee,
        retriever.knowledge.rules,
        as_of=as_of,
    )
    checks: list[RuleCheck] = []
    missing: set[str] = set()
    used: dict[str, PolicyEvidence] = {}
    for check in evaluation.checks:
        evidence = check.evidence
        if evidence is None:
            checks.append(check)
        elif citations.get(evidence.clause_id) == evidence:
            checks.append(check)
            used[evidence.clause_id] = evidence
        else:
            missing.add(evidence.clause_id)
            checks.append(
                RuleCheck(
                    rule_id=check.rule_id,
                    status=RuleStatus.UNKNOWN,
                    actual=check.actual,
                    expected="Matching retrieved and cited policy evidence is required.",
                )
            )
    status = summarize_checks(tuple(checks))
    if status == ComplianceStatus.COMPLIANT:
        explanation = (
            f"Within the cited policy limits; total {format_cents(evaluation.plan.total_cents)}. "
            "User selection and approval are still required."
        )
    elif status == ComplianceStatus.NON_COMPLIANT:
        failures = ", ".join(check.rule_id for check in checks if check.status == RuleStatus.FAIL)
        explanation = f"Not eligible: {failures}. See each failed check for values and evidence."
    else:
        explanation = (
            "Compliance cannot be confirmed: policy scope, version, validity or cited evidence "
            "is incomplete. This candidate cannot be selected."
        )
    return CandidateAssessment(
        candidate_id=candidate_id,
        selection=selection,
        evaluation=ComplianceResult(status=status, plan=evaluation.plan, checks=tuple(checks)),
        citations=tuple(used[key] for key in sorted(used)),
        explanation=explanation,
        missing_clauses=tuple(sorted(missing)),
    )
