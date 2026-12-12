import argparse
import json

from pydantic import ValidationError

from .agent_models import AgentError
from .azure_model import AzureResponse, AzureSettings, JsonObject
from .probe import send_once


def _forbidden_hint(body: bytes) -> str:
    unknown = (
        "[UNCLASSIFIED] No recognized error signature. Ask the resource administrator "
        "to check network access and authentication policy."
    )
    try:
        payload = JsonObject.model_validate_json(body).root
    except ValidationError:
        return unknown
    error = payload.get("error")
    if not isinstance(error, dict):
        return unknown
    raw_code, raw_message = error.get("code"), error.get("message")
    code = raw_code.casefold() if isinstance(raw_code, str) else ""
    message = raw_message.casefold() if isinstance(raw_message, str) else ""
    if code in ("authenticationtypedisabled", "keybasedauthenticationnotpermitted") or any(
        marker in message
        for marker in (
            "key based authentication is disabled",
            "key-based authentication is disabled",
        )
    ):
        return (
            "[KEY_AUTH_DISABLED] Response suggests API-key authentication is disabled. "
            "Ask the administrator about approved authentication; this probe uses an API key."
        )
    if "resource has been temporarily blocked" in message:
        return (
            "[RESOURCE_BLOCKED] Response suggests the resource is temporarily blocked. "
            "Ask the resource administrator to contact Azure support."
        )
    if code in ("publicnetworkaccessdisabled", "forbiddenbyfirewall") or any(
        marker in message
        for marker in (
            "virtual network",
            "firewall",
            "private endpoint",
            "ip restriction",
            "public access is disabled",
            "public network access is disabled",
        )
    ):
        return (
            "[NETWORK_POLICY] Response suggests a network access restriction. "
            "Check the approved VPN/network, resource IP allowlist and private-endpoint DNS "
            "with the administrator."
        )
    return unknown


def main() -> None:
    parser = argparse.ArgumentParser(
        description="One billable Azure connectivity probe; not an Agent quality evaluation."
    )
    parser.add_argument("--allow-live", action="store_true")
    args = parser.parse_args()
    if not args.allow_live:
        parser.error("The probe requires --allow-live and resource-use authorization.")
    try:
        settings = AzureSettings.from_env()
    except AgentError as error:
        parser.error(str(error))

    response = send_once(
        settings.chat_completions_url.get_secret_value(),
        {"api-key": settings.api_key.get_secret_value()},
        {
            "messages": [{"role": "user", "content": "Reply OK."}],
            "max_completion_tokens": 128,
            "stream": False,
        },
    )
    if response.status_code == 403:
        raise SystemExit(
            f"HTTP 403 {_forbidden_hint(response.content)} Original response body hidden."
        )
    if response.status_code != 200:
        raise SystemExit(f"HTTP {response.status_code}; response body hidden.")
    try:
        result = AzureResponse.model_validate_json(response.content)
    except ValidationError:
        raise SystemExit("Unexpected response format; response body hidden.") from None
    print(
        json.dumps(
            {
                "model": result.model,
                "usage": result.usage.model_dump(),
                "finish_reason": result.choices[0].finish_reason,
            },
            indent=2,
        )
    )
