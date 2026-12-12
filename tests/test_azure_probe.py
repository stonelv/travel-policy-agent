import json

import httpx
import pytest

from travel_policy_agent.azure_probe import main

URL = (
    "https://example.openai.azure.com/openai/deployments/test-model/"
    "chat/completions?api-version=2025-04-01-preview"
)
KEY = "fake-probe-test-key"


def mock_connection(
    monkeypatch: pytest.MonkeyPatch, reply: httpx.Response | httpx.TransportError
) -> list[httpx.Request]:
    monkeypatch.setenv("AZURE_OPENAI_CHAT_COMPLETIONS_URL", URL)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", KEY)
    monkeypatch.setattr("sys.argv", ["travel-azure-probe", "--allow-live"])
    requests: list[httpx.Request] = []
    client_type = httpx.Client

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if isinstance(reply, httpx.TransportError):
            raise reply
        return reply

    def client(*, timeout: float, follow_redirects: bool, trust_env: bool) -> httpx.Client:
        assert timeout == 30
        assert follow_redirects is False
        assert trust_env is False
        return client_type(
            transport=httpx.MockTransport(handle),
            timeout=timeout,
            follow_redirects=follow_redirects,
            trust_env=trust_env,
        )

    monkeypatch.setattr("travel_policy_agent.probe.httpx.Client", client)
    return requests


@pytest.mark.parametrize("reason", ["stop", "length"])
def test_probe_prints_only_metadata(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], reason: str
) -> None:
    requests = mock_connection(
        monkeypatch,
        httpx.Response(
            200,
            json={
                "model": "mock-model-version",
                "usage": {"prompt_tokens": 10, "completion_tokens": 128},
                "choices": [
                    {
                        "finish_reason": reason,
                        "message": {"content": "DO_NOT_PRINT_RESPONSE_CONTENT"},
                    }
                ],
            },
        ),
    )
    main()
    output = capsys.readouterr()
    assert json.loads(output.out) == {
        "model": "mock-model-version",
        "usage": {"prompt_tokens": 10, "completion_tokens": 128},
        "finish_reason": reason,
    }
    assert "billable" in output.err
    assert "DO_NOT_PRINT_RESPONSE_CONTENT" not in output.out + output.err
    assert KEY not in output.out + output.err and URL not in output.out + output.err
    assert len(requests) == 1
    assert requests[0].headers["api-key"] == KEY
    assert json.loads(requests[0].content) == {
        "messages": [{"role": "user", "content": "Reply OK."}],
        "max_completion_tokens": 128,
        "stream": False,
    }


def test_probe_requires_opt_in_before_network(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = mock_connection(monkeypatch, httpx.Response(200))
    monkeypatch.setattr("sys.argv", ["travel-azure-probe"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert not requests


def test_probe_requires_configuration_before_network(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = mock_connection(monkeypatch, httpx.Response(200))
    monkeypatch.delenv("AZURE_OPENAI_API_KEY")
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert not requests


@pytest.mark.parametrize("status", [302, 400, 401, 429, 503])
def test_probe_never_redirects_or_retries_http_failures(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    requests = mock_connection(
        monkeypatch,
        httpx.Response(status, text=KEY + URL, headers={"location": "https://example.invalid"}),
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert str(error.value) == f"HTTP {status}; response body hidden."
    assert len(requests) == 1


@pytest.mark.parametrize("error_type", [httpx.ConnectError, httpx.ReadTimeout])
def test_probe_hides_network_details(
    monkeypatch: pytest.MonkeyPatch, error_type: type[httpx.TransportError]
) -> None:
    requests = mock_connection(monkeypatch, error_type(KEY + URL))
    with pytest.raises(SystemExit, match="connection details hidden"):
        main()
    assert len(requests) == 1


@pytest.mark.parametrize("body", [KEY, '{"model":"test","choices":[]}', "x" * 1_000_001])
def test_probe_hides_invalid_response(monkeypatch: pytest.MonkeyPatch, body: str) -> None:
    requests = mock_connection(monkeypatch, httpx.Response(200, text=body))
    with pytest.raises(SystemExit, match="response body hidden"):
        main()
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("body", "category"),
    [
        (
            json.dumps(
                {
                    "error": {
                        "code": "403",
                        "message": (
                            f"Access denied due to Virtual Network/Firewall rules. {KEY} {URL}"
                        ),
                    }
                }
            ),
            "NETWORK_POLICY",
        ),
        (
            json.dumps({"error": {"code": "PublicNetworkAccessDisabled", "message": KEY}}),
            "NETWORK_POLICY",
        ),
        (
            json.dumps({"error": {"code": "AuthenticationTypeDisabled", "message": KEY}}),
            "KEY_AUTH_DISABLED",
        ),
        (
            json.dumps({"error": {"message": f"The resource has been temporarily blocked. {KEY}"}}),
            "RESOURCE_BLOCKED",
        ),
        (json.dumps({"error": {"code": KEY, "message": URL}}), "UNCLASSIFIED"),
        (f"<html>Forbidden {KEY} {URL}</html>", "UNCLASSIFIED"),
        ('["unexpected-error-shape"]', "UNCLASSIFIED"),
    ],
)
def test_probe_classifies_403_without_exposing_body(
    monkeypatch: pytest.MonkeyPatch,
    body: str,
    category: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    requests = mock_connection(monkeypatch, httpx.Response(403, text=body))
    with pytest.raises(SystemExit) as error:
        main()
    detail = str(error.value)
    output = capsys.readouterr()
    assert detail.startswith(f"HTTP 403 [{category}]")
    assert "response body hidden" in detail
    assert KEY not in detail + output.out + output.err
    assert URL not in detail + output.out + output.err
    assert len(requests) == 1
