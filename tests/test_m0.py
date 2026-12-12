import json
from datetime import date, datetime, timedelta

import pytest
from pydantic import BaseModel, ValidationError

from travel_policy_agent.compliance import UnknownQuoteError, evaluate, price_selection
from travel_policy_agent.demo import main
from travel_policy_agent.fixtures import load_demo
from travel_policy_agent.models import (
    CandidateSelection,
    Catalog,
    ComplianceResult,
    ComplianceStatus,
    FixtureBundle,
    FlightQuote,
    HotelQuote,
    Policy,
    RuleStatus,
    TripRequest,
)
from travel_policy_agent.policy import policy_evidence


def changed[T: BaseModel](model: T, **updates: object) -> T:
    return type(model).model_validate({**model.model_dump(), **updates})


@pytest.fixture
def bundle() -> FixtureBundle:
    return load_demo()


def assess(bundle: FixtureBundle) -> ComplianceResult:
    demo = bundle.demo
    return evaluate(
        demo.request,
        demo.selection,
        bundle.catalog,
        demo.employee,
        bundle.policy,
        as_of=demo.as_of,
    )


def with_selection(bundle: FixtureBundle, **updates: object) -> FixtureBundle:
    selection = changed(bundle.demo.selection, **updates)
    return changed(bundle, demo=changed(bundle.demo, selection=selection))


def with_outbound(bundle: FixtureBundle, **updates: object) -> FixtureBundle:
    flights = (changed(bundle.catalog.flights[0], **updates), *bundle.catalog.flights[1:])
    return changed(bundle, catalog=changed(bundle.catalog, flights=flights))


def with_hotel(bundle: FixtureBundle, **updates: object) -> FixtureBundle:
    hotels = (changed(bundle.catalog.hotels[0], **updates), *bundle.catalog.hotels[1:])
    return changed(bundle, catalog=changed(bundle.catalog, hotels=hotels))


def assert_rule(result: ComplianceResult, rule_id: str, status: RuleStatus) -> None:
    matches = [check for check in result.checks if check.rule_id == rule_id]
    assert len(matches) == 1
    assert matches[0].status == status


def test_demo_compliant_with_server_calculated_price(bundle: FixtureBundle) -> None:
    result = assess(bundle)
    assert result.status == ComplianceStatus.COMPLIANT
    assert result.plan.total_cents == 250000
    assert result.plan.nights == 2
    assert result.plan.simulated is True
    assert all(check.status == RuleStatus.PASS for check in result.checks)


@pytest.mark.parametrize("invalid", [-1, 1.25, "80000", True, None])
def test_money_rejects_negative_coerced_or_noninteger_values(
    bundle: FixtureBundle, invalid: object
) -> None:
    for model, field in (
        (bundle.catalog.flights[0], "price_cents"),
        (bundle.catalog.hotels[0], "nightly_price_cents"),
        (bundle.policy, "trip_limit_cents"),
    ):
        with pytest.raises(ValidationError):
            changed(model, **{field: invalid})


@pytest.mark.parametrize(
    "updates",
    [
        {"destination": "BJS"},
        {"return_date": date(2027, 1, 11)},
        {"return_date": date(2027, 1, 12)},
        {"needs_hotel": "false"},
        {"needs_hotel": 1},
        {"origin": "LON"},
        {"employee_grade": "executive"},
        {"budget_cents": 99999999},
    ],
)
def test_invalid_or_privileged_request_fields_are_rejected(
    bundle: FixtureBundle, updates: dict[str, object]
) -> None:
    with pytest.raises(ValidationError):
        changed(bundle.demo.request, **updates)


def test_same_day_trip_without_hotel_is_allowed(bundle: FixtureBundle) -> None:
    request = changed(
        bundle.demo.request, return_date=bundle.demo.request.departure_date, needs_hotel=False
    )
    assert request.return_date == request.departure_date


@pytest.mark.parametrize("field", ["origin", "departure_date", "needs_hotel"])
def test_incomplete_request_is_not_silently_defaulted(bundle: FixtureBundle, field: str) -> None:
    payload = bundle.demo.request.model_dump()
    del payload[field]
    with pytest.raises(ValidationError):
        TripRequest.model_validate(payload)


@pytest.mark.parametrize("field", ["price_cents", "total_cents", "approved", "employee_id"])
def test_selection_cannot_supply_prices_or_authority(bundle: FixtureBundle, field: str) -> None:
    with pytest.raises(ValidationError):
        changed(bundle.demo.selection, **{field: 1})


@pytest.mark.parametrize("field", ["outbound_quote_id", "return_quote_id", "hotel_quote_id"])
def test_unknown_quote_is_an_explicit_error(bundle: FixtureBundle, field: str) -> None:
    selection = changed(bundle.demo.selection, **{field: "invented"})
    with pytest.raises(UnknownQuoteError, match="invented") as error:
        price_selection(selection, bundle.catalog)
    assert error.value.code == "UNKNOWN_QUOTE"


def test_wrong_quote_category_is_rejected(bundle: FixtureBundle) -> None:
    selection = changed(bundle.demo.selection, outbound_quote_id="hotel-standard-v1")
    with pytest.raises(UnknownQuoteError):
        price_selection(selection, bundle.catalog)


def test_duplicate_catalog_ids_are_rejected(bundle: FixtureBundle) -> None:
    with pytest.raises(ValidationError, match="unique"):
        changed(bundle.catalog, flights=(*bundle.catalog.flights, bundle.catalog.flights[0]))
    hotel = changed(bundle.catalog.hotels[0], quote_id=bundle.catalog.flights[0].quote_id)
    with pytest.raises(ValidationError, match="unique"):
        changed(bundle.catalog, hotels=(hotel,))


@pytest.mark.parametrize("currency", ["USD", "", None])
def test_unsupported_currency_rejected(bundle: FixtureBundle, currency: object) -> None:
    with pytest.raises(ValidationError):
        changed(bundle.catalog.flights[0], currency=currency)


@pytest.mark.parametrize(
    ("amount", "expected"),
    [(99999, RuleStatus.PASS), (100000, RuleStatus.PASS), (100001, RuleStatus.FAIL)],
)
def test_each_flight_budget_boundary(
    bundle: FixtureBundle, amount: int, expected: RuleStatus
) -> None:
    for index, label in ((0, "outbound"), (1, "return")):
        flights = list(bundle.catalog.flights)
        flights[index] = changed(flights[index], price_cents=amount)
        variant = changed(bundle, catalog=changed(bundle.catalog, flights=tuple(flights)))
        result = assess(variant)
        assert_rule(result, f"{label}-budget", expected)
        assert result.status == (
            ComplianceStatus.COMPLIANT
            if expected == RuleStatus.PASS
            else ComplianceStatus.NON_COMPLIANT
        )


@pytest.mark.parametrize(
    ("amount", "expected"),
    [(49999, RuleStatus.PASS), (50000, RuleStatus.PASS), (50001, RuleStatus.FAIL)],
)
def test_hotel_nightly_budget_boundary(
    bundle: FixtureBundle, amount: int, expected: RuleStatus
) -> None:
    assert_rule(assess(with_hotel(bundle, nightly_price_cents=amount)), "hotel-budget", expected)


@pytest.mark.parametrize(
    ("limit", "expected"),
    [(250001, RuleStatus.PASS), (250000, RuleStatus.PASS), (249999, RuleStatus.FAIL)],
)
def test_total_budget_boundary(bundle: FixtureBundle, limit: int, expected: RuleStatus) -> None:
    variant = changed(bundle, policy=changed(bundle.policy, trip_limit_cents=limit))
    assert_rule(assess(variant), "trip-budget", expected)


def test_integer_precision_for_huge_amounts(bundle: FixtureBundle) -> None:
    variant = with_outbound(bundle, price_cents=10**18 + 1)
    assert assess(variant).plan.total_cents == 10**18 + 170001


def test_business_cabin_fails_even_when_cheap(bundle: FixtureBundle) -> None:
    result = assess(with_selection(bundle, outbound_quote_id="flight-out-business-v1"))
    assert_rule(result, "outbound-cabin", RuleStatus.FAIL)
    assert_rule(result, "outbound-budget", RuleStatus.PASS)
    assert result.status == ComplianceStatus.NON_COMPLIANT


@pytest.mark.parametrize(
    ("updates", "rule"),
    [
        ({"outbound_quote_id": "flight-other-city-v1"}, "outbound-itinerary"),
        ({"return_quote_id": "flight-out-economy-v1"}, "return-itinerary"),
        ({"hotel_quote_id": "hotel-other-city-v1"}, "hotel-itinerary"),
        ({"hotel_quote_id": None}, "hotel-presence"),
    ],
)
def test_mismatched_itinerary_fails(
    bundle: FixtureBundle, updates: dict[str, object], rule: str
) -> None:
    result = assess(with_selection(bundle, **updates))
    assert_rule(result, rule, RuleStatus.FAIL)
    assert result.status == ComplianceStatus.NON_COMPLIANT


def test_wrong_flight_date_fails(bundle: FixtureBundle) -> None:
    result = assess(with_outbound(bundle, travel_date=date(2027, 1, 13)))
    assert_rule(result, "outbound-itinerary", RuleStatus.FAIL)


def test_wrong_hotel_dates_and_nights_fail(bundle: FixtureBundle) -> None:
    result = assess(with_hotel(bundle, check_out=date(2027, 1, 15)))
    assert result.plan.nights == 3
    assert_rule(result, "hotel-itinerary", RuleStatus.FAIL)


def test_no_hotel_trip_prices_flights_only(bundle: FixtureBundle) -> None:
    request = changed(bundle.demo.request, needs_hotel=False)
    variant = changed(bundle, demo=changed(bundle.demo, request=request))
    result = assess(with_selection(variant, hotel_quote_id=None))
    assert result.status == ComplianceStatus.COMPLIANT
    assert result.plan.total_cents == 170000
    assert result.plan.nights == 0
    assert result.plan.hotel is None
    assert not any(check.rule_id == "hotel-budget" for check in result.checks)


def test_unrequested_hotel_fails(bundle: FixtureBundle) -> None:
    variant = changed(
        bundle, demo=changed(bundle.demo, request=changed(bundle.demo.request, needs_hotel=False))
    )
    assert_rule(assess(variant), "hotel-presence", RuleStatus.FAIL)


@pytest.mark.parametrize(
    ("seconds", "expected"), [(-1, RuleStatus.PASS), (0, RuleStatus.FAIL), (1, RuleStatus.FAIL)]
)
def test_quote_expiry_is_exclusive(
    bundle: FixtureBundle, seconds: int, expected: RuleStatus
) -> None:
    as_of = bundle.catalog.flights[0].expires_at + timedelta(seconds=seconds)
    result = assess(changed(bundle, demo=changed(bundle.demo, as_of=as_of)))
    for quote in (*bundle.catalog.flights[:2], bundle.catalog.hotels[0]):
        assert_rule(result, f"quote-validity:{quote.quote_id}", expected)


def test_naive_evaluation_time_rejected(bundle: FixtureBundle) -> None:
    demo = bundle.demo
    with pytest.raises(ValueError, match="timezone"):
        evaluate(
            demo.request,
            demo.selection,
            bundle.catalog,
            demo.employee,
            bundle.policy,
            as_of=datetime(2027, 1, 1),
        )


def test_missing_policy_is_unknown(bundle: FixtureBundle) -> None:
    demo = bundle.demo
    result = evaluate(
        demo.request, demo.selection, bundle.catalog, demo.employee, None, as_of=demo.as_of
    )
    assert result.status == ComplianceStatus.UNKNOWN
    assert_rule(result, "policy-reference", RuleStatus.UNKNOWN)
    assert not any(check.rule_id.endswith("-budget") for check in result.checks)


@pytest.mark.parametrize("updates", [{"version": "old"}, {"policy_id": "other"}])
def test_mismatched_policy_reference_is_unknown(
    bundle: FixtureBundle, updates: dict[str, object]
) -> None:
    result = assess(changed(bundle, policy=changed(bundle.policy, **updates)))
    assert result.status == ComplianceStatus.UNKNOWN
    assert_rule(result, "policy-reference", RuleStatus.UNKNOWN)


@pytest.mark.parametrize(
    "updates", [{"employee_grades": ("executive",)}, {"cities": ("BJS", "CAN")}]
)
def test_policy_outside_scope_is_unknown(bundle: FixtureBundle, updates: dict[str, object]) -> None:
    result = assess(changed(bundle, policy=changed(bundle.policy, **updates)))
    assert result.status == ComplianceStatus.UNKNOWN
    assert_rule(result, "policy-scope", RuleStatus.UNKNOWN)
    assert not any(check.rule_id.endswith("-budget") for check in result.checks)


@pytest.mark.parametrize(
    "updates",
    [
        {"valid_until": date(2027, 1, 13)},
        {"valid_from": date(2027, 1, 2)},
        {"valid_from": date(2026, 1, 1), "valid_until": date(2026, 12, 31)},
    ],
)
def test_policy_must_cover_evaluation_and_entire_trip(
    bundle: FixtureBundle, updates: dict[str, object]
) -> None:
    result = assess(changed(bundle, policy=changed(bundle.policy, **updates)))
    assert result.status == ComplianceStatus.UNKNOWN
    assert_rule(result, "policy-validity", RuleStatus.UNKNOWN)


def test_policy_validity_endpoints_are_inclusive(bundle: FixtureBundle) -> None:
    policy = changed(bundle.policy, valid_until=bundle.demo.request.return_date)
    assert assess(changed(bundle, policy=policy)).status == ComplianceStatus.COMPLIANT


def test_evaluation_uses_shanghai_calendar_date(bundle: FixtureBundle) -> None:
    as_of = datetime.fromisoformat("2026-12-31T16:00:00+00:00")
    result = assess(changed(bundle, demo=changed(bundle.demo, as_of=as_of)))
    assert result.status == ComplianceStatus.COMPLIANT
    as_of = datetime.fromisoformat("2027-01-12T16:00:00+00:00")
    result = assess(changed(bundle, demo=changed(bundle.demo, as_of=as_of)))
    assert_rule(result, "travel-date", RuleStatus.FAIL)


def test_known_invalid_candidate_remains_invalid_with_unknown_policy(bundle: FixtureBundle) -> None:
    variant = with_selection(bundle, hotel_quote_id=None)
    variant = changed(variant, policy=changed(variant.policy, version="old"))
    result = assess(variant)
    assert result.status == ComplianceStatus.NON_COMPLIANT
    assert_rule(result, "policy-reference", RuleStatus.UNKNOWN)


@pytest.mark.parametrize(
    "updates",
    [
        {"valid_until": date(2026, 12, 31)},
        {"cities": ("BJS", "BJS")},
        {"employee_grades": ()},
        {"allowed_cabins": ()},
    ],
)
def test_invalid_policy_contract_rejected(
    bundle: FixtureBundle, updates: dict[str, object]
) -> None:
    with pytest.raises(ValidationError):
        changed(bundle.policy, **updates)


def test_invalid_quote_contracts_rejected(bundle: FixtureBundle) -> None:
    with pytest.raises(ValidationError):
        changed(bundle.catalog.flights[0], destination="BJS")
    with pytest.raises(ValidationError):
        changed(bundle.catalog.hotels[0], check_out=date(2027, 1, 12))
    with pytest.raises(ValidationError):
        changed(bundle.catalog.flights[0], expires_at=datetime(2027, 1, 2))


def test_evidence_matches_exact_policy_version_and_rules(bundle: FixtureBundle) -> None:
    evidence = policy_evidence(bundle.policy)
    assert len(evidence) == 6
    assert evidence["flight-budget"].text == "Each flight must cost at most 1000.00 CNY."
    assert evidence["hotel-budget"].text == "Each hotel night must cost at most 500.00 CNY."
    assert evidence["trip-budget"].text == "The entire trip must cost at most 3000.00 CNY."
    for check in assess(bundle).checks:
        if check.evidence:
            assert check.evidence == evidence[check.evidence.clause_id]
            assert check.evidence.policy_id == bundle.policy.policy_id
            assert check.evidence.version == bundle.policy.version
            assert check.evidence.source.endswith(f"/2027.1#{check.evidence.clause_id}")
    updated = changed(bundle.policy, version="2027.2", trip_limit_cents=250001)
    assert policy_evidence(updated)["trip-budget"].text.endswith("2500.01 CNY.")
    assert policy_evidence(updated)["trip-budget"].version == "2027.2"


@pytest.mark.parametrize(
    "model", [TripRequest, CandidateSelection, FlightQuote, HotelQuote, Catalog, Policy]
)
def test_contract_json_schema_forbids_extra_fields(model: type[BaseModel]) -> None:
    assert model.model_json_schema()["additionalProperties"] is False


def test_cli_output_is_explicitly_offline_and_not_a_booking(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main()
    output = json.loads(capsys.readouterr().out)
    assert output["milestone"] == "M0"
    assert output["mode"] == "offline_deterministic"
    assert output["simulated"] is True
    assert output["as_of"] == "2027-01-01T10:00:00+08:00"
    assert output["compliance"]["status"] == "compliant"
    assert output["compliance"]["plan"]["total_cents"] == 250000
    assert "booking_id" not in output
