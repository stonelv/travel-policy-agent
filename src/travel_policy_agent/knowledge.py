import re
from datetime import date, datetime
from typing import Annotated, Literal, Self
from zoneinfo import ZoneInfo

from pydantic import Field, model_validator

from .models import (
    City,
    Contract,
    EmployeeContext,
    Identifier,
    Policy,
    PolicyEvidence,
    PolicyReference,
    TripRequest,
)
from .policy import policy_evidence


class CitationReference(PolicyReference):
    clause_id: Identifier


class PolicyDocument(PolicyReference):
    valid_from: date
    valid_until: date
    employee_grades: Annotated[tuple[Identifier, ...], Field(min_length=1)]
    cities: Annotated[tuple[City, ...], Field(min_length=2)]
    clauses: Annotated[tuple[PolicyEvidence, ...], Field(min_length=1, max_length=6)]

    @model_validator(mode="after")
    def validate_document(self) -> Self:
        if self.valid_until < self.valid_from:
            raise ValueError("Document validity dates are reversed.")
        ids = [clause.clause_id for clause in self.clauses]
        if len(ids) != len(set(ids)):
            raise ValueError("Document clause IDs must be unique.")
        for clause in self.clauses:
            if (clause.policy_id, clause.version) != (self.policy_id, self.version):
                raise ValueError("Clause and document policy versions must match.")
            if len(clause.text) > 2000 or len(clause.source) > 1000:
                raise ValueError("Policy clause text or source exceeds the document limit.")
        return self


class PolicyKnowledge(Contract):
    employee: EmployeeContext
    rules: Policy | None
    documents: tuple[PolicyDocument, ...]

    @model_validator(mode="after")
    def validate_versions(self) -> Self:
        keys = [(document.policy_id, document.version) for document in self.documents]
        if len(keys) != len(set(keys)):
            raise ValueError("Only one document per policy ID and version is allowed.")
        return self


class PolicySearch(Contract):
    query: Annotated[str, Field(strict=True, min_length=1, max_length=500, pattern=r"\S")]
    top_k: Annotated[int, Field(strict=True, ge=1, le=6)] = 6


class RetrievalResult(Contract):
    status: Literal["found", "no_match", "unavailable"]
    clauses: tuple[PolicyEvidence, ...] = ()


def document_from_policy(policy: Policy) -> PolicyDocument:
    return PolicyDocument(
        policy_id=policy.policy_id,
        version=policy.version,
        valid_from=policy.valid_from,
        valid_until=policy.valid_until,
        employee_grades=policy.employee_grades,
        cities=policy.cities,
        clauses=tuple(policy_evidence(policy).values()),
    )


ALIASES = {
    "flight": ("flights", "airfare", "机票", "航班"),
    "hotel": ("hotels", "accommodation", "酒店", "住宿"),
    "night": ("nightly", "每晚"),
    "trip": ("journey", "total", "行程", "总价", "总额"),
    "budget": ("limit", "cap", "预算", "上限", "标准"),
    "cabin": ("cabins", "economy", "舱位", "舱等", "经济舱"),
    "scope": ("grade", "grades", "city", "cities", "职级", "城市", "适用范围"),
    "validity": ("effective", "expires", "生效", "有效期"),
}
STOP_WORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "what",
    "which",
    "my",
    "i",
    "for",
    "of",
    "to",
    "and",
    "or",
    "each",
    "must",
    "at",
    "most",
    "be",
    "both",
    "all",
    "with",
}


def _terms(text: str) -> set[str]:
    lowered = text.lower()
    terms = set(re.findall(r"[a-z][a-z0-9]*", lowered)) - STOP_WORDS
    for canonical, aliases in ALIASES.items():
        if any(alias in terms if alias.isascii() else alias in lowered for alias in aliases):
            terms.add(canonical)
    return terms


class PolicyRetriever:
    def __init__(self, knowledge: PolicyKnowledge, reference: PolicyReference) -> None:
        self.knowledge = knowledge
        self.reference = reference

    def document(self, request: TripRequest, *, as_of: datetime) -> PolicyDocument | None:
        if as_of.tzinfo is None or as_of.utcoffset() is None:
            raise ValueError("Policy retrieval time must include a timezone.")
        today = as_of.astimezone(ZoneInfo("Asia/Shanghai")).date()
        for document in self.knowledge.documents:
            if (
                (document.policy_id, document.version)
                == (self.reference.policy_id, self.reference.version)
                and self.knowledge.employee.grade in document.employee_grades
                and request.origin in document.cities
                and request.destination in document.cities
                and all(
                    document.valid_from <= day <= document.valid_until
                    for day in (today, request.departure_date, request.return_date)
                )
            ):
                return document
        return None

    def retrieve(
        self, search: PolicySearch, request: TripRequest, *, as_of: datetime
    ) -> RetrievalResult:
        document = self.document(request, as_of=as_of)
        if document is None:
            return RetrievalResult(status="unavailable")
        terms = _terms(search.query)
        scored = [
            (len(terms & _terms(f"{clause.clause_id} {clause.text}")), clause)
            for clause in document.clauses
        ]
        scored.sort(key=lambda item: (-item[0], item[1].clause_id))
        hits = tuple(clause for score, clause in scored if score > 0)[: search.top_k]
        return RetrievalResult(status="found" if hits else "no_match", clauses=hits)

    def matches_rules(self, document: PolicyDocument, evidence: PolicyEvidence) -> bool:
        rules = self.knowledge.rules
        if rules is None:
            return False
        return (
            (rules.policy_id, rules.version) == (self.reference.policy_id, self.reference.version)
            and document.valid_from == rules.valid_from
            and document.valid_until == rules.valid_until
            and set(document.employee_grades) == set(rules.employee_grades)
            and set(document.cities) == set(rules.cities)
            and policy_evidence(rules).get(evidence.clause_id) == evidence
        )
