import json

from .compliance import evaluate
from .fixtures import load_demo
from .policy import policy_evidence


def main() -> None:
    bundle = load_demo()
    scenario = bundle.demo
    result = evaluate(
        scenario.request,
        scenario.selection,
        bundle.catalog,
        scenario.employee,
        bundle.policy,
        as_of=scenario.as_of,
    )
    print(
        json.dumps(
            {
                "milestone": "M0",
                "mode": "offline_deterministic",
                "simulated": True,
                "as_of": scenario.as_of.isoformat(),
                "notice": "Fixed synthetic snapshot. Compliance does not authorize booking.",
                "compliance": result.model_dump(mode="json"),
                "policy_document": [
                    clause.model_dump(mode="json")
                    for clause in policy_evidence(bundle.policy).values()
                ],
            },
            indent=2,
        )
    )
