import json
import os
from collections.abc import Mapping
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field, JsonValue, SecretStr, ValidationError, model_validator

from .agent_models import ActionResponse, AgentError, FinishAction, ModelContext, ToolCall
from .model_runtime import (
    ChatModel,
    CompletionResponse,
    CostLimits,
    ModelChoice,
    ModelMessage,
    NativeCall,
    NativeFunction,
    ProviderSchemaError,
    RequestSettings,
    TokenUsage,
)
from .models import Contract, Identifier


class TrueSotaSettings(RequestSettings):
    base_url: SecretStr = SecretStr("https://true-sota.com/v1")
    model: Annotated[str, Field(strict=True, min_length=1, max_length=128, pattern=r"^[\w./:-]+$")]

    @model_validator(mode="after")
    def validate_endpoint(self) -> Self:
        url = urlsplit(self.base_url.get_secret_value())
        if (
            url.scheme != "https"
            or url.hostname != "true-sota.com"
            or url.port not in (None, 443)
            or url.username
            or url.password
            or url.query
            or url.fragment
            or url.path not in ("/v1", "/v1/")
        ):
            raise ValueError("Expected https://true-sota.com/v1 with an optional trailing slash.")
        if not self.api_key.get_secret_value().strip():
            raise ValueError("A dedicated TrueSOTA API key is required.")
        return self

    @property
    def responses_url(self) -> str:
        return self.base_url.get_secret_value().rstrip("/") + "/responses"

    @classmethod
    def from_env(cls, environment: Mapping[str, str] | None = None) -> Self:
        env = os.environ if environment is None else environment
        try:
            return cls(
                base_url=SecretStr(env.get("TRUE_SOTA_BASE_URL", "https://true-sota.com/v1")),
                api_key=SecretStr(env["TRUE_SOTA_API_KEY"]),
                model=env["TRUE_SOTA_MODEL"],
            )
        except (KeyError, ValueError):
            raise AgentError(
                "TRUE_SOTA_CONFIG",
                "TrueSOTA configuration is missing or invalid. Use base URL "
                "https://true-sota.com/v1 and a dedicated key/model; values are redacted.",
            ) from None


class ResponsesUsage(BaseModel):
    input_tokens: Annotated[int, Field(strict=True, ge=0)]
    output_tokens: Annotated[int, Field(strict=True, ge=0)]


class ResponsesEnvelope(BaseModel):
    model: Annotated[str, Field(min_length=1, max_length=256)]
    status: Literal["completed", "incomplete", "failed", "cancelled", "queued", "in_progress"]
    usage: ResponsesUsage
    output: tuple[dict[str, JsonValue], ...]


class ResponseFunction(BaseModel):
    call_id: Identifier
    name: Identifier
    arguments: str


class ResponseContent(BaseModel):
    type: Literal["output_text", "refusal"]
    text: str | None = None
    refusal: str | None = None


class ResponseMessage(BaseModel):
    role: Literal["assistant"]
    content: tuple[ResponseContent, ...]


def parse_response(content: bytes) -> CompletionResponse:
    response = ResponsesEnvelope.model_validate_json(content)
    calls: list[NativeCall] = []
    texts: list[str] = []
    refusal: str | None = None
    for item in response.output:
        kind = item.get("type")
        if kind == "function_call":
            try:
                call = ResponseFunction.model_validate(item)
            except ValidationError as error:
                raise ProviderSchemaError("response_item_schema", error) from None
            calls.append(
                NativeCall(
                    id=call.call_id,
                    type="function",
                    function=NativeFunction(name=call.name, arguments=call.arguments),
                )
            )
        elif kind == "message":
            try:
                message = ResponseMessage.model_validate(item)
            except ValidationError as error:
                raise ProviderSchemaError("response_item_schema", error) from None
            for part in message.content:
                if part.type == "output_text" and part.text is not None:
                    texts.append(part.text)
                elif part.type == "refusal" and part.refusal:
                    refusal = part.refusal
                else:
                    raise ProviderSchemaError("missing_output_text")
        elif kind != "reasoning":
            raise ProviderSchemaError("unsupported_output_item")
    reason = (
        ("tool_calls" if calls else "stop")
        if response.status == "completed"
        else "length"
        if response.status == "incomplete"
        else "failed"
    )
    return CompletionResponse(
        model=response.model,
        usage=TokenUsage(
            prompt_tokens=response.usage.input_tokens,
            completion_tokens=response.usage.output_tokens,
        ),
        choices=[
            ModelChoice(
                finish_reason=reason,
                message=ModelMessage(
                    content="".join(texts) if texts else None, refusal=refusal, tool_calls=calls
                ),
            )
        ],
        output_items=response.output,
    )


class ResponseHistory(Contract):
    items: tuple[dict[str, JsonValue], ...]
    observed_count: int
    pending: tuple[ToolCall, ...]
    messages: tuple[str, ...]


class TrueSotaModel(ChatModel[TrueSotaSettings]):
    mode: Literal["true_sota"] = "true_sota"

    def __init__(
        self,
        settings: TrueSotaSettings,
        limits: CostLimits,
        *,
        allow_live: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(settings, limits, allow_live=allow_live, transport=transport)
        self._histories: dict[str, ResponseHistory] = {}

    def _url(self) -> str:
        return self.settings.responses_url

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": "Bearer " + self.settings.api_key.get_secret_value(),
            "Content-Type": "application/json",
        }

    def _parse_response(self, content: bytes) -> CompletionResponse:
        return parse_response(content)

    def _continuation(self, context: ModelContext) -> tuple[dict[str, JsonValue], ...]:
        if context.run_id is None:
            raise AgentError(
                "MISSING_RUN_ID", "Responses continuation requires an isolated run ID."
            )
        history = self._histories.get(context.run_id)
        if history is None:
            if context.observations:
                raise AgentError(
                    "CONTINUATION_MISSING", "Responses tool-call history is unavailable."
                )
            return ()
        if history.messages != tuple(message.text for message in context.messages):
            raise AgentError("CONTINUATION_MISMATCH", "Responses history does not match this run.")
        observations = context.observations[history.observed_count :]
        if len(observations) != len(history.pending) or any(
            (observation.call_id, observation.name, observation.arguments)
            != (call.call_id, call.name, call.arguments)
            for observation, call in zip(observations, history.pending, strict=True)
        ):
            raise AgentError(
                "CONTINUATION_MISMATCH", "Tool outputs do not match pending Responses calls."
            )
        outputs: tuple[dict[str, JsonValue], ...] = tuple(
            {
                "type": "function_call_output",
                "call_id": observation.call_id,
                "output": observation.model_dump_json(exclude={"arguments"}),
            }
            for observation in observations
        )
        return (*history.items, *outputs)

    def _payload(
        self, phase: Literal["extract", "decide"], context: ModelContext
    ) -> dict[str, JsonValue]:
        if context.run_id is None:
            raise AgentError("MISSING_RUN_ID", "Responses requests require an isolated run ID.")
        inputs = self._messages(phase, context)
        if phase == "decide":
            inputs.extend(self._continuation(context))
        payload: dict[str, JsonValue] = {
            "model": self.settings.model,
            "input": inputs,
            "store": False,
            "stream": False,
            "include": ["reasoning.encrypted_content"],
            "max_output_tokens": self.settings.max_completion_tokens,
        }
        if phase == "extract":
            payload["text"] = {"format": {"type": "json_object"}}
        else:
            payload["tools"] = [
                {"type": "function", "name": name, "parameters": schema, "strict": False}
                for name, schema in self._schemas(context).items()
            ]
            payload["tool_choice"] = "required"
        return payload

    def _result(
        self,
        phase: Literal["extract", "decide"],
        response: CompletionResponse,
        context: ModelContext,
    ) -> str:
        normalized = super()._result(phase, response, context)
        if context.run_id is None:
            raise AgentError("MISSING_RUN_ID", "Responses requests require an isolated run ID.")
        if phase == "extract":
            self._histories.pop(context.run_id, None)
            return normalized
        action = ActionResponse.model_validate_json(normalized).root
        if isinstance(action, FinishAction):
            self._histories.pop(context.run_id, None)
            return normalized
        for item in response.output_items:
            if item.get("type") == "reasoning" and (
                not isinstance(item.get("encrypted_content"), str) or not item["encrypted_content"]
            ):
                raise AgentError(
                    "CONTINUATION_UNSUPPORTED",
                    "Provider omitted encrypted reasoning needed for stateless tool continuation.",
                )
        items = (*self._continuation(context), *response.output_items)
        if len(json.dumps(items, ensure_ascii=False).encode()) > self.settings.max_input_bytes:
            raise AgentError(
                "CONTEXT_BUDGET", "Responses continuation exceeds the input byte budget."
            )
        self._histories[context.run_id] = ResponseHistory(
            items=items,
            observed_count=len(context.observations),
            pending=action.calls,
            messages=tuple(message.text for message in context.messages),
        )
        return normalized
