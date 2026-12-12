import argparse
import asyncio
import json
from datetime import timedelta
from typing import Literal

from .agent import AgentSession
from .agent_demo import search_action
from .agent_models import CandidateIds, FinishAction, RunResult, ToolAction, ToolCall
from .fixtures import load_demo
from .knowledge import CitationReference, PolicyKnowledge, document_from_policy
from .models import PolicyReference
from .scripted_model import ExtractionStep, ScriptedModel

Scenario = Literal["recommend", "over-budget", "missing-evidence", "select"]
POLICY_QUERY = "flight hotel trip budget cabin scope validity"


def make_guided_demo(scenario: Scenario) -> tuple[AgentSession, str]:
    bundle = load_demo()
    document = document_from_policy(bundle.policy)
    documents = () if scenario == "missing-evidence" else (document,)
    knowledge = PolicyKnowledge(
        employee=bundle.demo.employee, rules=bundle.policy, documents=documents
    )
    search = ToolAction.model_validate_json(search_action(bundle.demo.request))
    tools = ToolAction(
        kind="tools",
        calls=(
            *search.calls,
            ToolCall(call_id="policy", name="retrieve_policy", arguments={"query": POLICY_QUERY}),
        ),
    )
    standard = CandidateIds.model_validate(bundle.demo.selection.model_dump(exclude={"policy"}))
    expensive = CandidateIds(
        outbound_quote_id="flight-out-expensive-v1",
        return_quote_id=standard.return_quote_id,
        hotel_quote_id=standard.hotel_quote_id,
    )
    citations = (
        tuple(
            CitationReference(
                policy_id=clause.policy_id, version=clause.version, clause_id=clause.clause_id
            )
            for clause in document.clauses
        )
        if documents
        else ()
    )
    finish = FinishAction(
        kind="finish",
        candidates=(expensive,) if scenario == "over-budget" else (expensive, standard),
        citations=citations,
    )
    message = "Plan a policy-compliant Beijing to Shanghai trip, Jan 12-14, 2027, with a hotel."
    model = ScriptedModel(
        (ExtractionStep(message, bundle.demo.request.model_dump_json()),),
        (tools.model_dump_json(), finish.model_dump_json()),
    )
    agent = AgentSession(
        model,
        bundle.catalog,
        PolicyReference(policy_id=bundle.policy.policy_id, version=bundle.policy.version),
        as_of=bundle.demo.as_of,
        knowledge=knowledge,
    )
    return agent, message


async def run_guided_demo(scenario: Scenario) -> tuple[RunResult, ...]:
    agent, message = make_guided_demo(scenario)
    result = await agent.advance(message)
    if scenario != "select":
        return (result,)
    if result.recommended_candidate_id is None:
        raise RuntimeError("Selection demonstration did not produce an eligible candidate.")
    selected = await agent.select(
        result.recommended_candidate_id,
        revision=result.revision,
        as_of=load_demo().demo.as_of + timedelta(minutes=1),
    )
    return result, selected


def main() -> None:
    parser = argparse.ArgumentParser(description="M2 grounded policy guidance (offline scripted).")
    parser.add_argument(
        "--scenario",
        choices=("recommend", "over-budget", "missing-evidence", "select"),
        default="recommend",
    )
    args = parser.parse_args()
    scenario: Scenario = args.scenario
    results = asyncio.run(run_guided_demo(scenario))
    print(
        json.dumps(
            {
                "milestone": "M2",
                "mode": "offline_scripted",
                "simulated": True,
                "notice": (
                    "Lexical retrieval and deterministic rule checks are real; model actions "
                    "are scripted. Selection is not approval or booking."
                ),
                "turns": [result.model_dump(mode="json") for result in results],
            },
            indent=2,
        )
    )
    if results[-1].status == "FAILED":
        raise SystemExit(1)
