"""ui/client.py against httpx.MockTransport: requests sent, and every failure turned into an
ApiError with a clear message. No network, no Streamlit."""
import json

import httpx
import pytest

from ui.client import DEFAULT_TIMEOUT, SESSION_GONE, ApiClient, ApiError

BASE = "http://api:8000"


def make(handler, **kwargs):
    seen = []

    def record(request):
        seen.append(request)
        return handler(request)

    return ApiClient(BASE, "k3y", transport=httpx.MockTransport(record), **kwargs), seen


def reply(status=200, body=None):
    return lambda request: httpx.Response(status, json=body)


def body_of(request):
    return json.loads(request.content) if request.content else None


# ---------------------------------------------------------------- requests

def test_default_timeout_is_300s():
    client, _ = make(reply(200, {}))
    assert DEFAULT_TIMEOUT == 300.0 and client.timeout == 300.0


def test_every_request_sends_the_api_key():
    client, seen = make(reply(200, {"status": "ok", "indexed_resumes": 27}))
    assert client.health() == {"status": "ok", "indexed_resumes": 27}
    assert seen[0].headers["X-API-Key"] == "k3y"
    assert (seen[0].method, str(seen[0].url)) == ("GET", f"{BASE}/health")


def test_sample_jds():
    client, seen = make(reply(200, [{"name": "jd_01.txt", "text": "TITLE: X"}]))
    assert client.sample_jds() == [{"name": "jd_01.txt", "text": "TITLE: X"}]
    assert seen[0].url.path == "/sample-jds"


def test_match_sends_all_parameters_and_returns_matches():
    client, seen = make(reply(200, {"matches": [{"candidate_name": "A"}]}))
    result = client.match("python dev", mode="hybrid_rerank", top_k=7, min_years=3, must_have_skills=("Python", "SQL"))
    assert result == [{"candidate_name": "A"}]
    assert (seen[0].method, seen[0].url.path) == ("POST", "/match")
    assert body_of(seen[0]) == {"query": "python dev", "mode": "hybrid_rerank", "top_k": 7, "min_years": 3,
                                "must_have_skills": ["Python", "SQL"]}


def test_create_session():
    client, seen = make(reply(201, {"session_id": "abc", "requirements": {}, "candidates": []}))
    assert client.create_session("TITLE: X")["session_id"] == "abc"
    assert (seen[0].method, seen[0].url.path, body_of(seen[0])) == ("POST", "/sessions", {"job_description": "TITLE: X"})


def test_send_message():
    client, seen = make(reply(200, {"reply": "Alice.", "intent": "compare"}))
    assert client.send_message("abc", "compare them")["reply"] == "Alice."
    assert (seen[0].method, seen[0].url.path, body_of(seen[0])) == ("POST", "/sessions/abc/messages",
                                                                     {"message": "compare them"})


def test_delete_session():
    client, seen = make(lambda r: httpx.Response(204))
    assert client.delete_session("abc") is True
    assert (seen[0].method, seen[0].url.path) == ("DELETE", "/sessions/abc")


def test_delete_of_an_expired_session_is_not_an_error():
    client, _ = make(reply(404, {"detail": "Session not found"}))
    assert client.delete_session("abc") is False


# ---------------------------------------------------------------- errors

@pytest.mark.parametrize("status, call, expected", [
    (401, lambda c: c.health(), "rejected the API key"),
    (401, lambda c: c.match("q"), "rejected the API key"),
    (404, lambda c: c.send_message("abc", "hi"), SESSION_GONE),
    (409, lambda c: c.send_message("abc", "hi"), "A turn is still running"),
    (409, lambda c: c.delete_session("abc"), "A turn is still running"),
    (429, lambda c: c.create_session("jd"), "session limit"),
    (500, lambda c: c.create_session("jd"), "internal error"),
    (418, lambda c: c.health(), "HTTP 418"),
])
def test_status_codes_become_clear_messages(status, call, expected):
    client, _ = make(reply(status, {"detail": "server detail"}))
    with pytest.raises(ApiError) as caught:
        call(client)
    assert expected in caught.value.message
    assert caught.value.status == status
    assert "Traceback" not in caught.value.message


def test_404_on_a_session_says_to_start_a_new_one():
    client, _ = make(reply(404, {"detail": "Session not found (it may have expired)."}))
    with pytest.raises(ApiError) as caught:
        client.send_message("abc", "hi")
    assert 'Click "New session"' in caught.value.message


@pytest.mark.parametrize("detail", ["The LLM service is unavailable; try again later.",
                                    "The embedding service is unavailable; try again later."])
def test_503_passes_on_which_service_is_down(detail):
    client, _ = make(reply(503, {"detail": detail}))
    with pytest.raises(ApiError) as caught:
        client.match("q")
    assert caught.value.message == detail and caught.value.status == 503


def test_503_without_a_detail_has_a_generic_message():
    client, _ = make(lambda r: httpx.Response(503, text="Service Unavailable"))
    with pytest.raises(ApiError, match="LLM or embedding service is unavailable"):
        client.health()


def test_422_lists_the_fields():
    detail = [{"type": "string_too_long", "loc": ["body", "message"], "msg": "String should have at most 2000 characters"}]
    client, _ = make(reply(422, {"detail": detail}))
    with pytest.raises(ApiError) as caught:
        client.send_message("abc", "x" * 3000)
    assert caught.value.message == "The API rejected the input: message: String should have at most 2000 characters"


@pytest.mark.parametrize("session_path", [True, False])
def test_timeout(session_path):
    def slow(request):
        raise httpx.ReadTimeout("timed out", request=request)

    client, _ = make(slow, timeout=300)
    with pytest.raises(ApiError) as caught:
        client.send_message("abc", "hi") if session_path else client.match("q")
    assert "did not answer within 300 seconds" in caught.value.message
    assert ("may still be running" in caught.value.message) is session_path
    assert caught.value.status is None


@pytest.mark.parametrize("error", [httpx.ConnectError("refused"), httpx.RemoteProtocolError("dropped")])
def test_connection_errors(error):
    def broken(request):
        raise error

    client, _ = make(broken)
    with pytest.raises(ApiError) as caught:
        client.health()
    assert caught.value.message.startswith(f"Could not connect to the API at {BASE}")
    assert caught.value.status is None


def test_non_json_success_body():
    client, _ = make(lambda r: httpx.Response(200, text="<html>proxy page</html>"))
    with pytest.raises(ApiError, match="not JSON"):
        client.health()


def test_non_ascii_api_key_is_a_clear_error():
    with pytest.raises(ApiError, match="non-ASCII"):
        ApiClient(BASE, "ключ")
