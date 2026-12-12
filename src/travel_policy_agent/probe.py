import sys
from typing import Literal

import httpx
from pydantic import JsonValue


def send_once(
    url: str,
    headers: dict[str, str],
    payload: dict[str, JsonValue] | None,
    *,
    method: Literal["GET", "POST"] = "POST",
) -> httpx.Response:
    print(
        "Sending one read-only model-list request (no generation, no retries)."
        if method == "GET"
        else "Sending one billable probe (128 completion tokens maximum, no retries). "
        "USD cost is unknown until pricing is confirmed.",
        file=sys.stderr,
    )
    try:
        with httpx.Client(timeout=30, follow_redirects=False, trust_env=False) as client:
            response = (
                client.get(url, headers=headers)
                if method == "GET"
                else client.post(url, headers=headers, json=payload)
            )
    except httpx.HTTPError:
        raise SystemExit("Network request failed; connection details hidden.") from None
    if len(response.content) > 1_000_000:
        raise SystemExit(
            f"HTTP {response.status_code}: response exceeded the size limit; response body hidden."
        )
    return response
