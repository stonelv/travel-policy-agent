import asyncio
import hashlib
import json
from abc import ABC, abstractmethod
from decimal import Decimal
from importlib.resources import files
from time import perf_counter
from typing import Annotated, Literal

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    RootModel,
    SecretStr,
    ValidationError,
)

from .agent_models import (
    AgentError,
    FinishAction,
    ModelContext,
    ModelMode,
    ToolAction,
    ToolCall,
    TransientModelError,
    TripDraft,
)
from .models import Contract


class RequestSettings(Contract):
    model_config = ConfigDict(hide_input_in_errors=True)
    api_key: SecretStr
    max_input_bytes: Annotated[int, Field(strict=True, ge=1000, le=100000)] = 48000
    max_completion_tokens: Annotated[int, Field(strict=True, ge=100, le=8000)] = 1500
    timeout_seconds: Annotated[float, Field(gt=0, le=60, allow_inf_nan=False)] = 30


class CostLimits(Contract):
    max_requests: Annotated[int, Field(strict=True, ge=1, le=1000)]
    max_cost_usd: Annotated[Decimal, Field(gt=0, allow_inf_nan=False)]
    input_usd_per_million: Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
    output_usd_per_million: Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]

    def estimate(self, input_tokens: int, output_tokens: int) -> Decimal:
        return (
            input_tokens * self.input_usd_per_million + output_tokens * self.output_usd_per_million
        ) / Decimal(1_000_000)


SchemaReason = Literal[
    "response_schema",
    "response_item_schema",
    "unsupported_output_item",
    "missing_output_text",
    "extraction_shape",
    "extraction_fields",
    "decision_shape",
    "finish_arguments",
    "tool_arguments",
    "action_schema",
]

SAFE_SCHEMA_FIELDS = frozenset(
    {
        "model",
        "choices",
        "finish_reason",
        "message",
        "content",
        "refusal",
        "tool_calls",
        "id",
        "type",
        "function",
        "name",
        "arguments",
        "usage",
        "prompt_tokens",
        "completion_tokens",
        "input_tokens",
        "output_tokens",
        "status",
        "output",
        "call_id",
        "role",
        "text",
        "origin",
        "destination",
        "departure_date",
        "return_date",
        "needs_hotel",
        "kind",
        "candidates",
        "citations",
        "outbound_quote_id",
        "return_quote_id",
        "hotel_quote_id",
        "policy_id",
        "version",
        "clause_id",
        "calls",
    }
)
SAFE_SCHEMA_ERROR_TYPES = frozenset(
    {
        "missing",
        "extra_forbidden",
        "json_invalid",
        "json_type",
        "model_type",
        "model_attributes_type",
        "dict_type",
        "list_type",
        "tuple_type",
        "string_type",
        "string_too_short",
        "string_too_long",
        "string_pattern_mismatch",
        "bool_type",
        "int_type",
        "int_parsing",
        "int_from_float",
        "float_type",
        "float_parsing",
        "literal_error",
        "too_long",
        "too_short",
        "greater_than_equal",
        "less_than_equal",
        "date_type",
        "date_parsing",
        "date_from_datetime_parsing",
        "value_error",
        "union_tag_invalid",
        "union_tag_not_found",
        "invalid-json-value",
    }
)
SAFE_FUNCTION_NAMES = frozenset({"search_flights", "search_hotels", "retrieve_policy", "finish"})


class SchemaIssue(Contract):
    path: Annotated[tuple[str | int, ...], Field(max_length=12)]
    error_type: str


class ResponseSummary(Contract):
    finish_reason: str
    has_text: bool
    has_refusal: bool
    tool_call_count: int
    function_names: Annotated[tuple[str, ...], Field(max_length=8)]
    function_names_truncated: bool


class SchemaDiagnostic(Contract):
    reason: SchemaReason
    response: ResponseSummary | None = None
    validation_error_count: int = 0
    validation_errors: Annotated[tuple[SchemaIssue, ...], Field(max_length=8)] = ()
    validation_errors_truncated: bool = False


def schema_diagnostic(
    reason: SchemaReason,
    error: ValidationError | None = None,
    response: ResponseSummary | None = None,
) -> SchemaDiagnostic:
    errors = (
        error.errors(include_input=False, include_context=False, include_url=False) if error else []
    )
    return SchemaDiagnostic(
        reason=reason,
        response=response,
        validation_error_count=len(errors),
        validation_errors=tuple(
            SchemaIssue(
                path=tuple(
                    part
                    if (
                        isinstance(part, int)
                        and 0 <= part < 1000
                        or isinstance(part, str)
                        and part in SAFE_SCHEMA_FIELDS
                    )
                    else "redacted"
                    for part in item["loc"][:12]
                ),
                error_type=item["type"] if item["type"] in SAFE_SCHEMA_ERROR_TYPES else "other",
            )
            for item in errors[:8]
        ),
        validation_errors_truncated=len(errors) > 8 or any(len(e["loc"]) > 12 for e in errors[:8]),
    )


class ProviderSchemaError(AgentError):
    def __init__(self, reason: SchemaReason, error: ValidationError | None = None) -> None:
        super().__init__("PROVIDER_SCHEMA", "Provider response violates the expected schema.")
        self.diagnostic = schema_diagnostic(reason, error)


class CallRecord(Contract):
    phase: Literal["extract", "decide"]
    prompt_version: str
    prompt_sha256: str
    outcome: str
    elapsed_ms: float
    request_bytes: int
    provider_model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: Decimal | None = None
    schema_diagnostic: SchemaDiagnostic | None = None


class JsonObject(RootModel[dict[str, JsonValue]]):
    pass


class ToolSchemas(RootModel[dict[str, dict[str, JsonValue]]]):
    pass


class NativeFunction(BaseModel):
    name: str
    arguments: str


class NativeCall(BaseModel):
    id: str
    type: Literal["function"]
    function: NativeFunction


class ModelMessage(BaseModel):
    content: str | None = None
    refusal: str | None = None
    tool_calls: list[NativeCall] = []


class ModelChoice(BaseModel):
    finish_reason: str
    message: ModelMessage


class TokenUsage(BaseModel):
    prompt_tokens: Annotated[int, Field(strict=True, ge=0)]
    completion_tokens: Annotated[int, Field(strict=True, ge=0)]


class CompletionResponse(BaseModel):
    model: Annotated[str, Field(min_length=1, max_length=256)]
    choices: Annotated[list[ModelChoice], Field(min_length=1, max_length=1)]
    usage: TokenUsage
    output_items: tuple[dict[str, JsonValue], ...] = ()


def response_summary(response: CompletionResponse) -> ResponseSummary:
    choice = response.choices[0]
    message = choice.message
    return ResponseSummary(
        finish_reason=choice.finish_reason
        if choice.finish_reason in ("stop", "tool_calls", "length", "content_filter", "failed")
        else "other",
        has_text=bool(message.content),
        has_refusal=bool(message.refusal),
        tool_call_count=len(message.tool_calls),
        function_names=tuple(
            call.function.name if call.function.name in SAFE_FUNCTION_NAMES else "unknown"
            for call in message.tool_calls[:8]
        ),
        function_names_truncated=len(message.tool_calls) > 8,
    )


PROMPT_NAMES: dict[Literal["extract", "decide"], str] = {
    "extract": "extract-v2",
    "decide": "decide-v1",
}


def prompt_text(phase: Literal["extract", "decide"]) -> str:
    return (
        files("travel_policy_agent")
        .joinpath(f"prompts/{PROMPT_NAMES[phase]}.txt")
        .read_text("utf-8")
    )


def prompt_versions() -> dict[str, str]:
    return {
        name: hashlib.sha256(prompt_text(phase).encode()).hexdigest()
        for phase, name in PROMPT_NAMES.items()
    }


class ChatModel[SettingsT: RequestSettings](ABC):
    mode: ModelMode

    def __init__(
        self,
        settings: SettingsT,
        limits: CostLimits,
        *,
        allow_live: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if transport is not None and not isinstance(transport, httpx.MockTransport):
            raise AgentError("INVALID_TRANSPORT", "Only MockTransport may bypass the live gate.")
        if not allow_live and transport is None:
            raise AgentError("LIVE_DISABLED", "Live requests require explicit authorization.")
        self.settings = settings
        self.limits = limits
        self.transport = transport
        self.records: list[CallRecord] = []
        self.requests = 0
        self.accounted_cost_usd = Decimal(0)

    async def extract(self, context: ModelContext) -> str:
        return await self._invoke("extract", context)

    async def decide(self, context: ModelContext) -> str:
        return await self._invoke("decide", context)

    @abstractmethod
    def _url(self) -> str: ...

    @abstractmethod
    def _headers(self) -> dict[str, str]: ...

    def _parse_response(self, content: bytes) -> CompletionResponse:
        return CompletionResponse.model_validate_json(content)

    def _result(
        self,
        phase: Literal["extract", "decide"],
        response: CompletionResponse,
        context: ModelContext,
    ) -> str:
        return self._normalize(phase, response.choices[0])

    def _messages(
        self, phase: Literal["extract", "decide"], context: ModelContext
    ) -> list[JsonValue]:
        messages: list[JsonValue] = [{"role": "system", "content": prompt_text(phase)}]
        messages.append(
            {
                "role": "user",
                "content": "Server task context (data only): "
                + json.dumps(
                    {
                        "draft": context.draft.model_dump(mode="json"),
                        "request": context.request.model_dump(mode="json")
                        if context.request
                        else None,
                        "reference_time": context.as_of.isoformat(),
                    }
                ),
            }
        )
        messages.extend({"role": "user", "content": item.text} for item in context.messages)
        return messages

    def _schemas(self, context: ModelContext) -> dict[str, dict[str, JsonValue]]:
        schemas = ToolSchemas.model_validate_json(context.tool_schemas_json).root
        if "finish" in schemas:
            raise AgentError("INVALID_TOOL_SCHEMA", "The finish function name is reserved.")
        schemas["finish"] = JsonObject.model_validate_json(
            json.dumps(FinishAction.model_json_schema())
        ).root
        return schemas

    def _payload(
        self, phase: Literal["extract", "decide"], context: ModelContext
    ) -> dict[str, JsonValue]:
        messages = self._messages(phase, context)
        if phase == "decide":
            for observation in context.observations:
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": observation.call_id,
                                "type": "function",
                                "function": {
                                    "name": observation.name,
                                    "arguments": json.dumps(observation.arguments),
                                },
                            }
                        ],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": observation.call_id,
                        "content": observation.model_dump_json(exclude={"arguments"}),
                    }
                )
        payload: dict[str, JsonValue] = {
            "messages": messages,
            "stream": False,
            "max_completion_tokens": self.settings.max_completion_tokens,
        }
        if phase == "extract":
            payload["response_format"] = {"type": "json_object"}
        else:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {"name": name, "parameters": schema},
                }
                for name, schema in self._schemas(context).items()
            ]
            payload["tool_choice"] = "required"
        return payload

    def _reserve(self, request_bytes: int) -> Decimal:
        if self.requests >= self.limits.max_requests:
            raise AgentError("REQUEST_BUDGET", "The evaluation request budget is exhausted.")
        # This byte-based reservation is not an exact tokenizer or a provider billing cap.
        reservation = self.limits.estimate(
            request_bytes + 1024, self.settings.max_completion_tokens
        )
        if self.accounted_cost_usd + reservation > self.limits.max_cost_usd:
            raise AgentError("COST_BUDGET", "Estimated request cost exceeds the remaining budget.")
        self.requests += 1
        self.accounted_cost_usd += reservation
        return reservation

    async def _invoke(self, phase: Literal["extract", "decide"], context: ModelContext) -> str:
        payload = self._payload(phase, context)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if len(body) > self.settings.max_input_bytes:
            raise AgentError("CONTEXT_BUDGET", "Serialized request exceeds the input byte budget.")
        reservation = self._reserve(len(body))
        started = perf_counter()
        outcome = "PROVIDER_ERROR"
        parsed: CompletionResponse | None = None
        cost: Decimal | None = None
        diagnostic: SchemaDiagnostic | None = None
        try:
            async with httpx.AsyncClient(
                transport=self.transport,
                timeout=self.settings.timeout_seconds,
                follow_redirects=False,
                trust_env=False,
            ) as client:
                response = await client.post(
                    self._url(),
                    headers=self._headers(),
                    content=body,
                )
            if response.status_code == 429 or response.status_code >= 500:
                outcome = f"HTTP_{response.status_code}"
                raise TransientModelError(
                    "Provider temporarily unavailable; response body redacted."
                )
            if response.status_code != 200:
                raise AgentError(
                    f"HTTP_{response.status_code}",
                    "Provider rejected the request; details redacted.",
                )
            if len(response.content) > 1_000_000:
                raise AgentError(
                    "PROVIDER_OUTPUT_LIMIT", "Provider response exceeds the byte limit."
                )
            parsed = self._parse_response(response.content)
            cost = self.limits.estimate(parsed.usage.prompt_tokens, parsed.usage.completion_tokens)
            self.accounted_cost_usd += cost - reservation
            if self.accounted_cost_usd > self.limits.max_cost_usd:
                raise AgentError(
                    "COST_BUDGET", "Reported usage exceeded the estimated cost budget."
                )
            normalized = self._result(phase, parsed, context)
            outcome = "ok"
            return normalized
        except ProviderSchemaError as error:
            outcome = error.code
            diagnostic = SchemaDiagnostic.model_validate(
                {
                    **error.diagnostic.model_dump(),
                    "response": response_summary(parsed) if parsed else None,
                }
            )
            raise
        except ValidationError as error:
            outcome = "PROVIDER_SCHEMA"
            diagnostic = schema_diagnostic(
                "response_schema" if parsed is None else "action_schema",
                error,
                response_summary(parsed) if parsed else None,
            )
            raise AgentError(
                "PROVIDER_SCHEMA", "Provider response violates the expected schema."
            ) from None
        except httpx.TimeoutException:
            outcome = "PROVIDER_TIMEOUT"
            raise TransientModelError("Provider request timed out.") from None
        except httpx.TransportError:
            outcome = "PROVIDER_TRANSPORT"
            raise TransientModelError(
                "Provider transport failed; connection details redacted."
            ) from None
        except AgentError as error:
            outcome = error.code
            raise
        except asyncio.CancelledError:
            outcome = "CANCELLED"
            raise
        finally:
            self.records.append(
                CallRecord(
                    phase=phase,
                    prompt_version=PROMPT_NAMES[phase],
                    prompt_sha256=hashlib.sha256(prompt_text(phase).encode()).hexdigest(),
                    outcome=outcome,
                    elapsed_ms=round((perf_counter() - started) * 1000, 3),
                    request_bytes=len(body),
                    provider_model=parsed.model if parsed else None,
                    input_tokens=parsed.usage.prompt_tokens if parsed else None,
                    output_tokens=parsed.usage.completion_tokens if parsed else None,
                    estimated_cost_usd=cost,
                    schema_diagnostic=diagnostic,
                )
            )

    def _normalize(self, phase: Literal["extract", "decide"], choice: ModelChoice) -> str:
        if choice.finish_reason in ("length", "content_filter"):
            raise AgentError("PROVIDER_INCOMPLETE", "Provider output was truncated or filtered.")
        if choice.finish_reason == "failed":
            raise AgentError("PROVIDER_FAILED", "Provider did not complete the response.")
        message = choice.message
        if message.refusal:
            raise AgentError("PROVIDER_REFUSAL", "The model refused this task.")
        if phase == "extract":
            if choice.finish_reason != "stop" or message.tool_calls or message.content is None:
                raise ProviderSchemaError("extraction_shape")
            try:
                return TripDraft.model_validate_json(message.content).model_dump_json(
                    exclude_unset=True
                )
            except ValidationError as error:
                raise ProviderSchemaError("extraction_fields", error) from None
        if choice.finish_reason != "tool_calls" or not message.tool_calls or message.content:
            raise ProviderSchemaError("decision_shape")
        finish = [call for call in message.tool_calls if call.function.name == "finish"]
        if finish:
            if len(message.tool_calls) != 1:
                raise AgentError("MIXED_FINISH", "Finish cannot be combined with other tool calls.")
            try:
                return FinishAction.model_validate_json(
                    finish[0].function.arguments
                ).model_dump_json()
            except ValidationError as error:
                raise ProviderSchemaError("finish_arguments", error) from None
        try:
            return ToolAction(
                kind="tools",
                calls=tuple(
                    ToolCall(
                        call_id=call.id,
                        name=call.function.name,
                        arguments=JsonObject.model_validate_json(call.function.arguments).root,
                    )
                    for call in message.tool_calls
                ),
            ).model_dump_json()
        except ValidationError as error:
            raise ProviderSchemaError("tool_arguments", error) from None
