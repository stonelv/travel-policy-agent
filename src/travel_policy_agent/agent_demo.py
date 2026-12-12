import argparse
import asyncio
import json
from datetime import date
from typing import Literal

from .agent import AgentSession
from .agent_models import RunResult
from .fixtures import load_demo
from .models import PolicyReference, TripRequest
from .scripted_model import ExtractionStep, ScriptedModel
from .tools import FlightSearch, HotelSearch

Scenario = Literal["complete", "clarification", "no-results"]


def search_action(request: TripRequest) -> str:
    calls = [
        {
            "call_id": label,
            "name": "search_flights",
            "arguments": FlightSearch(
                origin=origin, destination=destination, travel_date=travel_date
            ).model_dump(mode="json"),
        }
        for label, origin, destination, travel_date in (
            ("outbound", request.origin, request.destination, request.departure_date),
            ("return", request.destination, request.origin, request.return_date),
        )
    ]
    if request.needs_hotel:
        calls.append(
            {
                "call_id": "hotel",
                "name": "search_hotels",
                "arguments": HotelSearch(
                    city=request.destination,
                    check_in=request.departure_date,
                    check_out=request.return_date,
                ).model_dump(mode="json"),
            }
        )
    return json.dumps({"kind": "tools", "calls": calls})


def make_demo(scenario: Scenario) -> tuple[AgentSession, tuple[str, ...]]:
    bundle = load_demo()
    request = bundle.demo.request
    if scenario == "no-results":
        request = TripRequest(
            origin="BJS",
            destination="SHA",
            departure_date=date(2027, 2, 12),
            return_date=date(2027, 2, 14),
            needs_hotel=True,
        )
    first_message = (
        f"Plan a trip from Beijing to Shanghai on {request.departure_date}, "
        f"returning {request.return_date}, with a hotel."
    )
    steps: tuple[ExtractionStep, ...]
    if scenario == "clarification":
        first_message = "Plan a trip from Beijing to Shanghai on 2027-01-12."
        second_message = "Return on 2027-01-14. I need a hotel."
        steps = (
            ExtractionStep(
                first_message,
                json.dumps({"origin": "BJS", "destination": "SHA", "departure_date": "2027-01-12"}),
            ),
            ExtractionStep(
                second_message, json.dumps({"return_date": "2027-01-14", "needs_hotel": True})
            ),
        )
    else:
        steps = (ExtractionStep(first_message, request.model_dump_json()),)
    candidates = (
        []
        if scenario == "no-results"
        else [bundle.demo.selection.model_dump(mode="json", exclude={"policy"})]
    )
    model = ScriptedModel(
        steps,
        (
            search_action(request),
            json.dumps({"kind": "finish", "candidates": candidates}),
        ),
    )
    session = AgentSession(
        model,
        bundle.catalog,
        PolicyReference(policy_id=bundle.policy.policy_id, version=bundle.policy.version),
        as_of=bundle.demo.as_of,
    )
    return session, tuple(step.message for step in steps)


async def run_demo(scenario: Scenario) -> tuple[RunResult, ...]:
    session, messages = make_demo(scenario)
    results = []
    for message in messages:
        results.append(await session.advance(message))
    return tuple(results)


def main() -> None:
    parser = argparse.ArgumentParser(description="M1 scripted offline Agent demonstration.")
    parser.add_argument(
        "--scenario", choices=("complete", "clarification", "no-results"), default="clarification"
    )
    args = parser.parse_args()
    scenario: Scenario = args.scenario
    results = asyncio.run(run_demo(scenario))
    print(
        json.dumps(
            {
                "milestone": "M1",
                "mode": "offline_scripted",
                "simulated": True,
                "notice": (
                    "Fixed scripted extraction/actions, not real language understanding. "
                    "Candidates are not compliance recommendations, approvals or bookings."
                ),
                "turns": [result.model_dump(mode="json") for result in results],
            },
            indent=2,
        )
    )
    if results[-1].status == "FAILED":
        raise SystemExit(1)
