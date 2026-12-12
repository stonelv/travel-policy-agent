from collections import deque
from dataclasses import dataclass
from typing import Literal, Protocol

from .agent_models import AgentError, ModelContext


class ModelAdapter(Protocol):
    @property
    def mode(self) -> Literal["offline_scripted"]: ...

    async def extract(self, context: ModelContext) -> str: ...

    async def decide(self, context: ModelContext) -> str: ...


@dataclass(frozen=True)
class ExtractionStep:
    message: str
    response: str


class ScriptedModel:
    """Replay explicit test responses; this adapter does not interpret natural language."""

    mode: Literal["offline_scripted"] = "offline_scripted"

    def __init__(self, extractions: tuple[ExtractionStep, ...], actions: tuple[str, ...]) -> None:
        self._extractions = deque(extractions)
        self._actions = deque(actions)

    async def extract(self, context: ModelContext) -> str:
        if not self._extractions:
            raise AgentError("SCRIPT_EXHAUSTED", "No extraction response remains in this script.")
        step = self._extractions[0]
        if context.messages[-1].text != step.message:
            raise AgentError("SCRIPT_MISMATCH", "Message does not match the offline demonstration.")
        self._extractions.popleft()
        return step.response

    async def decide(self, context: ModelContext) -> str:
        if not self._actions:
            raise AgentError("SCRIPT_EXHAUSTED", "No action response remains in this script.")
        return self._actions.popleft()
