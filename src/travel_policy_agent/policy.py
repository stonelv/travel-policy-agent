from .models import Policy, PolicyEvidence


def format_cents(value: int) -> str:
    return f"{value // 100}.{value % 100:02d} CNY"


def policy_evidence(policy: Policy) -> dict[str, PolicyEvidence]:
    """Render synthetic clauses from the same versioned rules used by the evaluator."""
    clauses = {
        "flight-budget": (
            f"Each flight must cost at most {format_cents(policy.flight_limit_cents)}."
        ),
        "hotel-budget": (
            f"Each hotel night must cost at most {format_cents(policy.hotel_nightly_limit_cents)}."
        ),
        "trip-budget": (
            f"The entire trip must cost at most {format_cents(policy.trip_limit_cents)}."
        ),
        "cabin": f"Allowed cabins: {', '.join(policy.allowed_cabins)}.",
        "scope": (
            f"Employee grades: {', '.join(policy.employee_grades)}. "
            f"Covered cities: {', '.join(policy.cities)}."
        ),
        "validity": (
            f"Both the evaluation date and all travel dates must be within "
            f"{policy.valid_from.isoformat()} to {policy.valid_until.isoformat()}, inclusive."
        ),
    }
    return {
        clause_id: PolicyEvidence(
            policy_id=policy.policy_id,
            version=policy.version,
            clause_id=clause_id,
            text=text,
            source=f"synthetic://policies/{policy.policy_id}/{policy.version}#{clause_id}",
        )
        for clause_id, text in clauses.items()
    }
