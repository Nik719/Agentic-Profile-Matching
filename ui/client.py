"""HTTP client for the matching API, used by ui/app.py. Depends only on httpx (no Streamlit), so it
can be unit-tested with httpx.MockTransport. Every failure becomes ApiError with a message that is
safe to show to the user as-is."""
import httpx

DEFAULT_TIMEOUT = 300.0  # seconds; an agent turn often takes 1-2 minutes on the free tier

SESSION_GONE = ("This session has expired or no longer exists (sessions are kept in memory and "
                "expire after a period without use). Click \"New session\" to start again.")
MESSAGES = {
    401: "The API rejected the API key. Check that API_KEY for the UI matches the API's API_KEY.",
    409: "A turn is still running for this session. Wait for it to finish, then retry.",
    429: ("The API has reached its session limit (MAX_SESSIONS). Click \"New session\" to free "
          "this one, or try again later."),
    503: "The LLM or embedding service is unavailable; try again later.",
}


class ApiError(Exception):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.message = message
        self.status = status  # HTTP status, or None for timeouts and connection errors


def _detail(response):
    try:
        return response.json().get("detail")
    except (ValueError, AttributeError):
        return None


def _error_for(response, session_path):
    status = response.status_code
    detail = _detail(response)
    if status == 404 and session_path:
        return ApiError(SESSION_GONE, status)
    if status == 422:
        if isinstance(detail, list):
            parts = [f"{'.'.join(str(x) for x in e.get('loc', [])[1:]) or 'input'}: {e.get('msg', '')}"
                     for e in detail if isinstance(e, dict)]
            return ApiError("The API rejected the input: " + "; ".join(parts), status)
        return ApiError("The API rejected the input.", status)
    if status == 503:
        # the API says which service is down (LLM or embedding); its detail is a fixed short message
        return ApiError(detail if isinstance(detail, str) else MESSAGES[503], status)
    if status in MESSAGES:
        return ApiError(MESSAGES[status], status)
    if status >= 500:
        return ApiError("The API hit an internal error; see its log (docker compose logs api).", status)
    return ApiError(f"Unexpected response from the API (HTTP {status}).", status)


class ApiClient:
    def __init__(self, base_url, api_key, timeout=DEFAULT_TIMEOUT, transport=None):
        if not api_key.isascii():
            raise ApiError("API_KEY contains non-ASCII characters; HTTP headers cannot carry them.")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._http = httpx.Client(base_url=self.base_url, headers={"X-API-Key": api_key},
                                  timeout=timeout, transport=transport)

    def close(self):
        self._http.close()

    def _request(self, method, path, json=None, session_path=False):
        try:
            response = self._http.request(method, path, json=json)
        except httpx.TimeoutException:
            hint = (" The turn may still be running on the server: wait, then retry." if session_path else "")
            raise ApiError(f"The API did not answer within {self.timeout:.0f} seconds.{hint}") from None
        except (httpx.TransportError, httpx.InvalidURL):
            raise ApiError(f"Could not connect to the API at {self.base_url}. Is it running? "
                           "(docker compose ps)") from None
        if response.is_success:
            if response.status_code == 204:
                return None
            try:
                return response.json()
            except ValueError:
                raise ApiError("The API returned a response that is not JSON.", response.status_code) from None
        raise _error_for(response, session_path)

    def health(self):
        return self._request("GET", "/health")

    def sample_jds(self):
        return self._request("GET", "/sample-jds")

    def match(self, query, mode="hybrid", top_k=10, min_years=0, must_have_skills=()):
        body = {"query": query, "mode": mode, "top_k": top_k, "min_years": min_years,
                "must_have_skills": list(must_have_skills)}
        return self._request("POST", "/match", json=body)["matches"]

    def create_session(self, job_description):
        return self._request("POST", "/sessions", json={"job_description": job_description})

    def send_message(self, session_id, message):
        return self._request("POST", f"/sessions/{session_id}/messages", json={"message": message},
                             session_path=True)

    def delete_session(self, session_id):
        """True if deleted, False if it was already gone (expired or never created)."""
        try:
            self._request("DELETE", f"/sessions/{session_id}", session_path=True)
        except ApiError as error:
            if error.status == 404:
                return False
            raise
        return True
