from importlib.resources import files

from .models import FixtureBundle


def load_demo() -> FixtureBundle:
    content = files("travel_policy_agent").joinpath("data/demo.json").read_text(encoding="utf-8")
    return FixtureBundle.model_validate_json(content)
