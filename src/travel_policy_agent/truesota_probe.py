import argparse
import json
from typing import Annotated

from pydantic import BaseModel, Field, ValidationError

from .agent_models import AgentError
from .model_runtime import JsonObject
from .probe import send_once
from .truesota_model import TrueSotaSettings, parse_response


class ListedModel(BaseModel):
    id: Annotated[str, Field(strict=True, min_length=1, max_length=128, pattern=r"^[\w./:-]+$")]


class ModelList(BaseModel):
    data: Annotated[tuple[ListedModel, ...], Field(max_length=1000)]


def _error_hint(body: bytes) -> str:
    try:
        payload = JsonObject.model_validate_json(body).root
    except ValidationError:
        return "[NON_JSON_ERROR] The response is not a standard JSON error; check gateway routing."
    error = payload.get("error")
    if isinstance(error, dict):
        raw_code, raw_message = error.get("code"), error.get("message")
        code = raw_code.casefold() if isinstance(raw_code, str) else ""
        message = raw_message.casefold() if isinstance(raw_message, str) else ""
        if code in ("model_not_found", "model_not_available", "unsupported_model", "invalid_model"):
            return "[MODEL_UNAVAILABLE] Check the model ID and this key's model permissions."
        if code in ("no_available_channel", "channel_not_found", "no_available_accounts") or (
            "no available" in message and ("channel" in message or "account" in message)
        ):
            return (
                "[NO_ROUTE_FOR_KEY] Ask the provider to check the key's group and upstream route."
            )
        if code in ("route_not_found", "endpoint_not_found", "unsupported_endpoint"):
            return "[ENDPOINT_UNAVAILABLE] Ask the provider to confirm the Responses endpoint."
        if code in ("invalid_api_key", "invalid_token", "authentication_error"):
            return "[AUTHENTICATION] Check the dedicated TrueSOTA key and its access policy."
    return "[UNCLASSIFIED] No recognized error signature; check the provider's request log."


def main() -> None:
    parser = argparse.ArgumentParser(
        description="One TrueSOTA request: a billable Responses probe or read-only model listing."
    )
    parser.add_argument("--allow-live", action="store_true")
    parser.add_argument("--list-models", action="store_true")
    args = parser.parse_args()
    if not args.allow_live:
        parser.error("The probe requires --allow-live and permission to use TrueSOTA.")
    try:
        settings = TrueSotaSettings.from_env()
    except AgentError as error:
        parser.error(str(error))
    headers = {"Authorization": "Bearer " + settings.api_key.get_secret_value()}
    if args.list_models:
        response = send_once(
            settings.base_url.get_secret_value().rstrip("/") + "/models",
            headers,
            None,
            method="GET",
        )
    else:
        response = send_once(
            settings.responses_url,
            headers,
            {
                "model": settings.model,
                "input": "Reply OK.",
                "max_output_tokens": 128,
                "store": False,
                "stream": False,
            },
        )
    if response.status_code != 200:
        raise SystemExit(
            f"HTTP {response.status_code} {_error_hint(response.content)} "
            "Original response body hidden."
        )
    if args.list_models:
        try:
            listed = ModelList.model_validate_json(response.content)
        except ValidationError:
            raise SystemExit("Unexpected model-list format; response body hidden.") from None
        ids = [model.id for model in listed.data]
        print(
            json.dumps(
                {
                    "requested_model": settings.model,
                    "requested_model_listed": settings.model in ids,
                    "model_count": len(ids),
                    "models": ids,
                },
                indent=2,
            )
        )
        return
    try:
        result = parse_response(response.content)
    except (AgentError, ValidationError):
        raise SystemExit("Unexpected Responses format; response body hidden.") from None
    if result.choices[0].finish_reason == "failed":
        raise SystemExit("Provider did not complete the probe; response body hidden.")
    print(
        json.dumps(
            {
                "requested_model": settings.model,
                "model": result.model,
                "usage": {
                    "input_tokens": result.usage.prompt_tokens,
                    "output_tokens": result.usage.completion_tokens,
                },
                "finish_reason": result.choices[0].finish_reason,
            },
            indent=2,
        )
    )
