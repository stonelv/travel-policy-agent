from datetime import date
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictBool, model_validator

Identifier = Annotated[str, Field(strict=True, min_length=1, pattern=r"^[A-Za-z0-9_.-]+$")]
Cents = Annotated[int, Field(strict=True, ge=0)]
City = Literal["BJS", "SHA", "CAN"]
Cabin = Literal["economy", "business", "first"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TripRequest(Contract):
    origin: City
    destination: City
    departure_date: date
    return_date: date
    needs_hotel: StrictBool

    @model_validator(mode="after")
    def validate_itinerary(self) -> Self:
        if self.origin == self.destination:
            raise ValueError("Origin and destination must differ.")
        if self.return_date < self.departure_date:
            raise ValueError("Return date must not precede departure date.")
        if self.needs_hotel and self.return_date == self.departure_date:
            raise ValueError("A hotel stay requires at least one night.")
        return self


class EmployeeContext(Contract):
    employee_id: Identifier
    grade: Identifier


class Quote(Contract):
    quote_id: Identifier
    version: Identifier
    currency: Literal["CNY"] = "CNY"
    expires_at: AwareDatetime


class FlightQuote(Quote):
    origin: City
    destination: City
    travel_date: date
    cabin: Cabin
    price_cents: Cents

    @model_validator(mode="after")
    def validate_route(self) -> Self:
        if self.origin == self.destination:
            raise ValueError("A flight must connect different cities.")
        return self


class HotelQuote(Quote):
    city: City
    check_in: date
    check_out: date
    nightly_price_cents: Cents

    @model_validator(mode="after")
    def validate_stay(self) -> Self:
        if self.check_out <= self.check_in:
            raise ValueError("Check-out must be after check-in.")
        return self


class Catalog(Contract):
    flights: tuple[FlightQuote, ...]
    hotels: tuple[HotelQuote, ...]

    @model_validator(mode="after")
    def validate_unique_ids(self) -> Self:
        ids = [quote.quote_id for quote in (*self.flights, *self.hotels)]
        if len(ids) != len(set(ids)):
            raise ValueError("Quote IDs must be unique across the catalog.")
        return self


class PolicyReference(Contract):
    policy_id: Identifier
    version: Identifier


class Policy(PolicyReference):
    valid_from: date
    valid_until: date
    employee_grades: Annotated[tuple[Identifier, ...], Field(min_length=1)]
    cities: Annotated[tuple[City, ...], Field(min_length=2)]
    allowed_cabins: Annotated[tuple[Cabin, ...], Field(min_length=1)]
    currency: Literal["CNY"] = "CNY"
    flight_limit_cents: Cents
    hotel_nightly_limit_cents: Cents
    trip_limit_cents: Cents

    @model_validator(mode="after")
    def validate_policy(self) -> Self:
        if self.valid_until < self.valid_from:
            raise ValueError("Policy validity dates are reversed.")
        for values in (self.employee_grades, self.cities, self.allowed_cabins):
            if len(values) != len(set(values)):
                raise ValueError("Policy scope entries must be unique.")
        return self


class CandidateSelection(Contract):
    outbound_quote_id: Identifier
    return_quote_id: Identifier
    hotel_quote_id: Identifier | None = None
    policy: PolicyReference


class PricedPlan(Contract):
    outbound: FlightQuote
    inbound: FlightQuote
    hotel: HotelQuote | None
    nights: Annotated[int, Field(strict=True, ge=0)]
    total_cents: Cents
    currency: Literal["CNY"] = "CNY"
    simulated: Literal[True] = True


class PolicyEvidence(PolicyReference):
    clause_id: Identifier
    text: str
    source: str


class RuleStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class ComplianceStatus(StrEnum):
    COMPLIANT = "compliant"
    NON_COMPLIANT = "non_compliant"
    UNKNOWN = "unknown"


class RuleCheck(Contract):
    rule_id: str
    status: RuleStatus
    actual: str
    expected: str
    evidence: PolicyEvidence | None = None


class ComplianceResult(Contract):
    status: ComplianceStatus
    plan: PricedPlan
    checks: tuple[RuleCheck, ...]


class DemoScenario(Contract):
    as_of: AwareDatetime
    employee: EmployeeContext
    request: TripRequest
    selection: CandidateSelection


class FixtureBundle(Contract):
    simulated: Literal[True]
    catalog: Catalog
    policy: Policy
    demo: DemoScenario
