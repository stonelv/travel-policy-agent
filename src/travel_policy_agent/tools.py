import json
from datetime import date, datetime
from typing import Annotated

from pydantic import Field, JsonValue, ValidationError

from .agent_models import AgentError, ToolCall, ToolObservation
from .knowledge import PolicyRetriever, PolicySearch
from .models import Catalog, City, Contract, TripRequest


class FlightSearch(Contract):
    origin: City
    destination: City
    travel_date: Annotated[date, Field(strict=True)]


class HotelSearch(Contract):
    city: City
    check_in: Annotated[date, Field(strict=True)]
    check_out: Annotated[date, Field(strict=True)]


def tool_schemas(*, include_policy: bool = False) -> dict[str, dict[str, object]]:
    schemas = {
        "search_flights": FlightSearch.model_json_schema(),
        "search_hotels": HotelSearch.model_json_schema(),
    }
    if include_policy:
        schemas["retrieve_policy"] = PolicySearch.model_json_schema()
    return schemas


class ReadOnlyTools:
    def __init__(self, catalog: Catalog, *, retriever: PolicyRetriever | None = None) -> None:
        self.catalog = catalog
        self.retriever = retriever

    def validate(self, call: ToolCall, request: TripRequest) -> None:
        self._scope(call, request)

    def diagnostic_arguments(self, call: ToolCall, request: TripRequest) -> dict[str, JsonValue]:
        arguments, _ = self._scope(call, request)
        if isinstance(arguments, PolicySearch):
            return {"query_redacted": True, "top_k": arguments.top_k}
        return {key: str(value) for key, value in arguments.model_dump().items()}

    def _scope(
        self, call: ToolCall, request: TripRequest
    ) -> tuple[FlightSearch | HotelSearch | PolicySearch, str]:
        try:
            if call.name == "search_flights":
                flight = FlightSearch.model_validate_json(json.dumps(call.arguments))
                key = (flight.origin, flight.destination, flight.travel_date)
                if key == (request.origin, request.destination, request.departure_date):
                    return flight, "outbound"
                if key == (request.destination, request.origin, request.return_date):
                    return flight, "return"
            elif call.name == "search_hotels":
                hotel = HotelSearch.model_validate_json(json.dumps(call.arguments))
                if request.needs_hotel and (hotel.city, hotel.check_in, hotel.check_out) == (
                    request.destination,
                    request.departure_date,
                    request.return_date,
                ):
                    return hotel, "hotel"
            elif call.name == "retrieve_policy" and self.retriever is not None:
                return PolicySearch.model_validate_json(json.dumps(call.arguments)), "policy"
            else:
                raise AgentError("UNKNOWN_TOOL", f"Tool is not allowlisted: {call.name}")
        except ValidationError as error:
            raise AgentError(
                "INVALID_TOOL_ARGUMENTS", f"Arguments do not match the {call.name} schema."
            ) from error
        raise AgentError("TOOL_OUT_OF_SCOPE", "Tool arguments do not match the current trip.")

    async def execute(
        self, call: ToolCall, request: TripRequest, *, as_of: datetime
    ) -> ToolObservation:
        arguments, scope = self._scope(call, request)
        if as_of.tzinfo is None or as_of.utcoffset() is None:
            raise AgentError("INVALID_TIME", "Tool evaluation time must include a timezone.")
        if isinstance(arguments, PolicySearch):
            if self.retriever is None:
                raise AgentError("UNKNOWN_TOOL", "Policy retrieval is not enabled.")
            result = self.retriever.retrieve(arguments, request, as_of=as_of)
            return ToolObservation(
                call_id=call.call_id,
                name="retrieve_policy",
                scope="policy",
                evidence=result.clauses,
                retrieval_status=result.status,
                arguments=call.arguments,
            )
        if isinstance(arguments, FlightSearch):
            if scope not in ("outbound", "return"):
                raise AgentError("INVALID_TOOL_SCOPE", "Flight query has an invalid scope.")
            flights = tuple(
                quote
                for quote in self.catalog.flights
                if (quote.origin, quote.destination, quote.travel_date)
                == (arguments.origin, arguments.destination, arguments.travel_date)
                and as_of < quote.expires_at
            )
            return ToolObservation(
                call_id=call.call_id,
                name="search_flights",
                scope=scope,
                quotes=flights,
                arguments=call.arguments,
            )
        hotels = tuple(
            quote
            for quote in self.catalog.hotels
            if (quote.city, quote.check_in, quote.check_out)
            == (arguments.city, arguments.check_in, arguments.check_out)
            and as_of < quote.expires_at
        )
        return ToolObservation(
            call_id=call.call_id,
            name="search_hotels",
            scope="hotel",
            quotes=hotels,
            arguments=call.arguments,
        )
