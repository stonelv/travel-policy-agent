from datetime import datetime
from zoneinfo import ZoneInfo

from .models import (
    CandidateSelection,
    Catalog,
    ComplianceResult,
    ComplianceStatus,
    EmployeeContext,
    Policy,
    PolicyEvidence,
    PricedPlan,
    RuleCheck,
    RuleStatus,
    TripRequest,
)
from .policy import policy_evidence


class UnknownQuoteError(ValueError):
    code = "UNKNOWN_QUOTE"

    def __init__(self, quote_id: str) -> None:
        super().__init__(f"Quote not found in the requested catalog category: {quote_id}")
        self.quote_id = quote_id


def summarize_checks(checks: tuple[RuleCheck, ...]) -> ComplianceStatus:
    if any(item.status == RuleStatus.FAIL for item in checks):
        return ComplianceStatus.NON_COMPLIANT
    if any(item.status == RuleStatus.UNKNOWN for item in checks):
        return ComplianceStatus.UNKNOWN
    return ComplianceStatus.COMPLIANT


def price_selection(selection: CandidateSelection, catalog: Catalog) -> PricedPlan:
    flights = {quote.quote_id: quote for quote in catalog.flights}
    hotels = {quote.quote_id: quote for quote in catalog.hotels}
    for quote_id in (selection.outbound_quote_id, selection.return_quote_id):
        if quote_id not in flights:
            raise UnknownQuoteError(quote_id)
    hotel = None
    if selection.hotel_quote_id is not None:
        if selection.hotel_quote_id not in hotels:
            raise UnknownQuoteError(selection.hotel_quote_id)
        hotel = hotels[selection.hotel_quote_id]
    outbound = flights[selection.outbound_quote_id]
    inbound = flights[selection.return_quote_id]
    nights = (hotel.check_out - hotel.check_in).days if hotel else 0
    total = outbound.price_cents + inbound.price_cents
    if hotel:
        total += hotel.nightly_price_cents * nights
    return PricedPlan(
        outbound=outbound, inbound=inbound, hotel=hotel, nights=nights, total_cents=total
    )


def evaluate(
    request: TripRequest,
    selection: CandidateSelection,
    catalog: Catalog,
    employee: EmployeeContext,
    policy: Policy | None,
    *,
    as_of: datetime,
) -> ComplianceResult:
    """Assess a server-priced candidate; compliance is not approval or permission to book."""
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError("as_of must include a timezone.")
    plan = price_selection(selection, catalog)
    checks: list[RuleCheck] = []

    def check(
        rule_id: str,
        passed: bool,
        actual: str,
        expected: str,
        evidence: PolicyEvidence | None = None,
    ) -> None:
        checks.append(
            RuleCheck(
                rule_id=rule_id,
                status=RuleStatus.PASS if passed else RuleStatus.FAIL,
                actual=actual,
                expected=expected,
                evidence=evidence,
            )
        )

    today = as_of.astimezone(ZoneInfo("Asia/Shanghai")).date()
    check(
        "travel-date",
        request.departure_date >= today,
        str(request.departure_date),
        f"departure on or after {today}",
    )
    for label, quote, origin, destination, travel_date in (
        ("outbound", plan.outbound, request.origin, request.destination, request.departure_date),
        ("return", plan.inbound, request.destination, request.origin, request.return_date),
    ):
        check(
            f"{label}-itinerary",
            (quote.origin, quote.destination, quote.travel_date)
            == (origin, destination, travel_date),
            f"{quote.origin}->{quote.destination} {quote.travel_date}",
            f"{origin}->{destination} {travel_date}",
        )
    check(
        "hotel-presence",
        (plan.hotel is not None) == request.needs_hotel,
        str(plan.hotel is not None),
        str(request.needs_hotel),
    )
    if plan.hotel:
        check(
            "hotel-itinerary",
            (plan.hotel.city, plan.hotel.check_in, plan.hotel.check_out)
            == (request.destination, request.departure_date, request.return_date),
            f"{plan.hotel.city} {plan.hotel.check_in}/{plan.hotel.check_out}",
            f"{request.destination} {request.departure_date}/{request.return_date}",
        )
    quotes = [plan.outbound, plan.inbound]
    for quote in quotes:
        check(
            f"quote-validity:{quote.quote_id}",
            as_of < quote.expires_at,
            as_of.isoformat(),
            f"before {quote.expires_at.isoformat()}",
        )
    if plan.hotel:
        check(
            f"quote-validity:{plan.hotel.quote_id}",
            as_of < plan.hotel.expires_at,
            as_of.isoformat(),
            f"before {plan.hotel.expires_at.isoformat()}",
        )

    if policy is None or (policy.policy_id, policy.version) != (
        selection.policy.policy_id,
        selection.policy.version,
    ):
        checks.append(
            RuleCheck(
                rule_id="policy-reference",
                status=RuleStatus.UNKNOWN,
                actual="missing" if policy is None else f"{policy.policy_id}@{policy.version}",
                expected=f"{selection.policy.policy_id}@{selection.policy.version}",
            )
        )
    else:
        evidence = policy_evidence(policy)
        scope_matches = (
            employee.grade in policy.employee_grades
            and request.origin in policy.cities
            and request.destination in policy.cities
        )
        checks.append(
            RuleCheck(
                rule_id="policy-scope",
                status=RuleStatus.PASS if scope_matches else RuleStatus.UNKNOWN,
                actual=f"{employee.grade}: {request.origin}->{request.destination}",
                expected=evidence["scope"].text,
                evidence=evidence["scope"],
            )
        )
        dates = (today, request.departure_date, request.return_date)
        dates_match = all(policy.valid_from <= day <= policy.valid_until for day in dates)
        checks.append(
            RuleCheck(
                rule_id="policy-validity",
                status=RuleStatus.PASS if dates_match else RuleStatus.UNKNOWN,
                actual=", ".join(str(day) for day in dates),
                expected=evidence["validity"].text,
                evidence=evidence["validity"],
            )
        )
        # Limits from an inapplicable policy cannot establish compliance or a violation.
        if scope_matches and dates_match:
            for label, quote in (("outbound", plan.outbound), ("return", plan.inbound)):
                check(
                    f"{label}-cabin",
                    quote.cabin in policy.allowed_cabins,
                    quote.cabin,
                    ", ".join(policy.allowed_cabins),
                    evidence["cabin"],
                )
                check(
                    f"{label}-budget",
                    quote.price_cents <= policy.flight_limit_cents,
                    str(quote.price_cents),
                    f"<= {policy.flight_limit_cents} cents",
                    evidence["flight-budget"],
                )
            if plan.hotel:
                check(
                    "hotel-budget",
                    plan.hotel.nightly_price_cents <= policy.hotel_nightly_limit_cents,
                    str(plan.hotel.nightly_price_cents),
                    f"<= {policy.hotel_nightly_limit_cents} cents per night",
                    evidence["hotel-budget"],
                )
            check(
                "trip-budget",
                plan.total_cents <= policy.trip_limit_cents,
                str(plan.total_cents),
                f"<= {policy.trip_limit_cents} cents",
                evidence["trip-budget"],
            )
    return ComplianceResult(status=summarize_checks(tuple(checks)), plan=plan, checks=tuple(checks))
