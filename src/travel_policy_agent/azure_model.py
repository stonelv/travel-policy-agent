import os
import re
from collections.abc import Mapping
from typing import Literal, Self
from urllib.parse import parse_qs, urlsplit

from pydantic import SecretStr, model_validator

from .agent_models import AgentError
from .model_runtime import CallRecord as CallRecord
from .model_runtime import ChatModel, CompletionResponse, RequestSettings
from .model_runtime import CostLimits as CostLimits
from .model_runtime import JsonObject as JsonObject
from .model_runtime import prompt_versions as prompt_versions

AzureResponse = CompletionResponse


class AzureSettings(RequestSettings):
    chat_completions_url: SecretStr

    @model_validator(mode="after")
    def validate_endpoint(self) -> Self:
        url = urlsplit(self.chat_completions_url.get_secret_value())
        if (
            url.scheme != "https"
            or url.username
            or url.password
            or url.fragment
            or not url.hostname
            or not url.hostname.endswith(".openai.azure.com")
            or url.port not in (None, 443)
            or not re.fullmatch(r"/openai/deployments/[A-Za-z0-9_.-]+/chat/completions", url.path)
        ):
            raise ValueError("Expected an HTTPS Azure deployment Chat Completions URL.")
        query = parse_qs(url.query, keep_blank_values=True)
        versions = query.get("api-version", [])
        if (
            set(query) != {"api-version"}
            or len(versions) != 1
            or not re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:-preview)?", versions[0])
        ):
            raise ValueError(
                "The URL must contain exactly one api-version and no other query fields."
            )
        if not self.api_key.get_secret_value().strip():
            raise ValueError("An Azure API key is required.")
        return self

    @classmethod
    def from_env(cls, environment: Mapping[str, str] | None = None) -> Self:
        env = os.environ if environment is None else environment
        try:
            return cls(
                chat_completions_url=SecretStr(env["AZURE_OPENAI_CHAT_COMPLETIONS_URL"]),
                api_key=SecretStr(env["AZURE_OPENAI_API_KEY"]),
            )
        except (KeyError, ValueError):
            raise AgentError(
                "AZURE_CONFIG",
                "Azure URL/key configuration is missing or invalid; values are redacted.",
            ) from None


class AzureChatModel(ChatModel[AzureSettings]):
    mode: Literal["azure_openai"] = "azure_openai"

    def _url(self) -> str:
        return self.settings.chat_completions_url.get_secret_value()

    def _headers(self) -> dict[str, str]:
        return {
            "api-key": self.settings.api_key.get_secret_value(),
            "Content-Type": "application/json",
        }
