"""API tests: FastAPI TestClient with the agent (run_initial / run_turn), match() and the Chroma
count faked. No network, no ChromaDB, no API keys."""
import logging
import threading

import httpx
import pytest
from fastapi.testclient import TestClient

import matching_agent
from api import main as api_main
from api.sessions import SessionStore
from api.settings import Settings, SettingsError
from rag_engine import job_matcher

KEY = "test-key-123"
AUTH = {"X-API-Key": KEY}
JD = "TITLE: Backend Developer\nREQUIRED_SKILLS: Python, SQL\nEXPERIENCE_REQUIRED: 3+ years"


def agent_state(min_years=3, history=None):
    shortlist = [
        {"candidate_name": "Alice Smith", "match_score": 91, "matched_skills": ["Python", "SQL"],
         "detailed_report": "Alice report.",
         "final_verdict": {"recommendation": "hire", "confidence": "high", "justification": "Fits."}},
        {"candidate_name": "Bob Jones", "match_score": 70, "matched_skills": ["Python"],
         "detailed_report": "Bob report."},  # below the top 5 cut: no final_verdict
    ]
    return {"conversation_history": history or [], "job_description": JD,
            "requirements": {"must_have_skills": ["Python", "SQL"], "nice_to_have_skills": ["AWS"],
                             "min_years_experience": min_years},
            "candidate_shortlist": shortlist, "last_user_message": "", "next_action": ""}


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def fakes(monkeypatch):
    calls = {"initial": [], "turn": [], "match": []}

    def run_initial(jd_text):
        calls["initial"].append(jd_text)
        return agent_state()

    def run_turn(state, message):
        calls["turn"].append((state, message))
        history = state["conversation_history"] + [{"role": "user", "content": message},
                                                   {"role": "assistant", "content": "Alice is stronger."}]
        new_state = {**agent_state(min_years=1), "conversation_history": history}
        return new_state, matching_agent.TurnResult(intent="compare", reply="Alice is stronger.")

    def match(query, requirements=None, **kwargs):
        calls["match"].append((query, requirements, kwargs))
        return [{"candidate_name": "Alice Smith", "resume_path": "resumes/resume_01.txt", "match_score": 88,
                 "matched_skills": ["Python"], "relevant_excerpts": ["..."], "reasoning": "Matched on SKILLS.",
                 "semantic_score": 80.5, "keyword_score": 100.0, "rerank_score": 3.2}]

    monkeypatch.setattr(matching_agent, "run_initial", run_initial)
    monkeypatch.setattr(matching_agent, "run_turn", run_turn)
    monkeypatch.setattr(job_matcher, "match", match)
    monkeypatch.setattr(api_main, "indexed_resume_count", lambda: 27)
    return calls


@pytest.fixture
def make_client(fakes):
    def make(**overrides):
        clock = overrides.pop("clock", None) or FakeClock()
        settings = Settings(api_key=KEY, **overrides)
        store = SessionStore(settings.max_sessions, settings.session_ttl_min * 60, clock=clock)
        client = TestClient(api_main.create_app(settings, store), raise_server_exceptions=False)
        client.clock, client.store = clock, store
        return client
    return make


@pytest.fixture
def client(make_client):
    return make_client()


def create(client, jd=JD):
    response = client.post("/sessions", json={"job_description": jd}, headers=AUTH)
    assert response.status_code == 201, response.text
    return response.json()["session_id"]


# ---------------------------------------------------------------- settings and auth

def test_startup_without_api_key_fails(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    with pytest.raises(SettingsError, match="API_KEY is not set"):
        api_main.create_app()
    monkeypatch.setenv("API_KEY", "   ")
    with pytest.raises(SettingsError, match="API_KEY is not set"):
        api_main.create_app()


def test_settings_from_env_defaults_and_bad_values():
    s = Settings.from_env({"API_KEY": "k"})
    assert (s.max_sessions, s.session_ttl_min, s.max_jd_chars, s.max_message_chars) == (50, 60, 20000, 2000)
    assert "k" not in repr(s).replace("api_key", "")
    assert Settings.from_env({"API_KEY": "k", "MAX_SESSIONS": "5"}).max_sessions == 5
    for bad in ("abc", "0", "-1"):
        with pytest.raises(SettingsError, match="MAX_SESSIONS"):
            Settings.from_env({"API_KEY": "k", "MAX_SESSIONS": bad})


def test_health_is_open(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "indexed_resumes": 27}


def test_health_reports_unavailable_store(client, monkeypatch):
    def broken():
        raise RuntimeError("chroma down")
    monkeypatch.setattr(api_main, "indexed_resume_count", broken)
    response = client.get("/health")
    assert response.status_code == 503 and response.json()["status"] == "unavailable"


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": ""}, {"X-API-Key": KEY + "x"},
                                     {"X-API-Key": "ключ".encode()}], ids=["missing", "wrong", "empty", "longer", "non-ascii"])
@pytest.mark.parametrize("method, path, body", [
    ("post", "/match", {"query": "python"}),
    ("get", "/sample-jds", None),
    ("post", "/sessions", {"job_description": JD}),
    ("post", "/sessions/abc/messages", {"message": "hi"}),
    ("get", "/sessions/abc", None),
    ("delete", "/sessions/abc", None),
])
def test_protected_endpoints_need_the_key(client, fakes, headers, method, path, body):
    kwargs = {"json": body} if body is not None else {}
    response = client.request(method.upper(), path, headers=headers, **kwargs)
    assert response.status_code == 401
    assert fakes["initial"] == [] and fakes["match"] == []


# ---------------------------------------------------------------- validation

@pytest.mark.parametrize("body", [
    {"query": ""}, {"query": "   "}, {},
    {"query": "python", "mode": "bm25"},
    {"query": "python", "top_k": 0}, {"query": "python", "top_k": 21},
    {"query": "python", "min_years": -1},
    {"query": "python", "must_have_skills": [""]},
    {"query": "python", "unknown_field": 1},
])
def test_match_rejects_bad_input(client, fakes, body):
    response = client.post("/match", json=body, headers=AUTH)
    assert response.status_code == 422
    assert fakes["match"] == []


def test_oversize_inputs_are_422_and_not_echoed(make_client, fakes):
    client = make_client(max_jd_chars=100, max_message_chars=10)
    big = "x" * 101
    for path, body in [("/match", {"query": big}), ("/sessions", {"job_description": big})]:
        response = client.post(path, json=body, headers=AUTH)
        assert response.status_code == 422
        assert big not in response.text
    sid = create(client, jd="y" * 100)                                  # exactly at the limit is fine
    response = client.post(f"/sessions/{sid}/messages", json={"message": "z" * 11}, headers=AUTH)
    assert response.status_code == 422
    assert fakes["initial"] == ["y" * 100] and fakes["turn"] == [] and fakes["match"] == []


def test_validation_error_does_not_echo_input(client):
    response = client.post("/match", json={"query": "secret-jd-text", "mode": "bad"}, headers=AUTH)
    assert response.status_code == 422
    assert "secret-jd-text" not in response.text
    assert response.json()["detail"][0]["loc"] == ["body", "mode"]


@pytest.mark.parametrize("body", [{"job_description": ""}, {"job_description": "  \n "}, {}])
def test_create_session_rejects_empty_jd(client, fakes, body):
    assert client.post("/sessions", json=body, headers=AUTH).status_code == 422
    assert fakes["initial"] == []
    assert len(client.store) == 0


def test_empty_message_is_422(client, fakes):
    sid = create(client)
    assert client.post(f"/sessions/{sid}/messages", json={"message": " "}, headers=AUTH).status_code == 422
    assert fakes["turn"] == []


# ---------------------------------------------------------------- /match and /sample-jds

def test_match_passes_parameters_through(client, fakes):
    body = {"query": "python backend", "mode": "hybrid_rerank", "top_k": 7, "min_years": 4,
            "must_have_skills": ["Python", " SQL "]}
    response = client.post("/match", json=body, headers=AUTH)
    assert response.status_code == 200
    query, requirements, kwargs = fakes["match"][0]
    assert query == "python backend"
    assert requirements.must_have_skills == ["Python", "SQL"] and requirements.min_years == 4
    assert kwargs == {"mode": "hybrid_rerank", "top_k": 7}
    item = response.json()["matches"][0]
    assert item["semantic_score"] == 80.5 and item["keyword_score"] == 100.0 and item["rerank_score"] == 3.2
    assert "relevant_excerpts" not in item


def test_match_defaults(client, fakes):
    client.post("/match", json={"query": "python"}, headers=AUTH)
    _, requirements, kwargs = fakes["match"][0]
    assert kwargs == {"mode": "hybrid", "top_k": 10}
    assert requirements.must_have_skills == [] and requirements.min_years == 0


def test_sample_jds_lists_job_descriptions(client):
    response = client.get("/sample-jds", headers=AUTH)
    assert response.status_code == 200
    jds = response.json()
    assert [j["name"] for j in jds] == sorted(p.name for p in api_main.JD_DIR.glob("*.txt"))
    assert jds and all(j["text"].strip() for j in jds)


# ---------------------------------------------------------------- sessions

def test_create_session_returns_requirements_and_candidates(client, fakes):
    response = client.post("/sessions", json={"job_description": JD}, headers=AUTH)
    assert response.status_code == 201
    data = response.json()
    assert len(data["session_id"]) == 22                    # secrets.token_urlsafe(16)
    assert data["requirements"] == {"must_have_skills": ["Python", "SQL"], "nice_to_have_skills": ["AWS"],
                                    "min_years_experience": 3}
    alice, bob = data["candidates"]
    assert alice == {"name": "Alice Smith", "score": 91, "matched_skills": ["Python", "SQL"],
                     "report": "Alice report.",
                     "recommendation": {"recommendation": "hire", "confidence": "high", "justification": "Fits."}}
    assert bob["recommendation"] is None
    assert fakes["initial"] == [JD]


def test_session_ids_are_unique(client):
    assert len({create(client) for _ in range(5)}) == 5


def test_message_runs_one_turn_on_the_stored_state(client, fakes):
    sid = create(client)
    response = client.post(f"/sessions/{sid}/messages", json={"message": "compare Alice and Bob"}, headers=AUTH)
    assert response.status_code == 200
    data = response.json()
    assert data["intent"] == "compare" and data["reply"] == "Alice is stronger."
    assert data["requirements"]["min_years_experience"] == 1
    state, message = fakes["turn"][0]
    assert message == "compare Alice and Bob"
    assert state["requirements"]["min_years_experience"] == 3          # the state from session create

    # the new state is stored: the next turn starts from it
    client.post(f"/sessions/{sid}/messages", json={"message": "again"}, headers=AUTH)
    assert fakes["turn"][1][0]["requirements"]["min_years_experience"] == 1
    detail = client.get(f"/sessions/{sid}", headers=AUTH).json()
    assert [h["content"] for h in detail["history"]] == ["compare Alice and Bob", "Alice is stronger.",
                                                       "again", "Alice is stronger."]


def test_unknown_session_is_404(client):
    for method, kwargs in [("GET", {}), ("DELETE", {}), ("POST", {"json": {"message": "hi"}})]:
        path = "/sessions/nope" + ("/messages" if method == "POST" else "")
        assert client.request(method, path, headers=AUTH, **kwargs).status_code == 404


def test_delete_session(client):
    sid = create(client)
    assert client.delete(f"/sessions/{sid}", headers=AUTH).status_code == 204
    assert client.get(f"/sessions/{sid}", headers=AUTH).status_code == 404
    assert client.delete(f"/sessions/{sid}", headers=AUTH).status_code == 404
    assert len(client.store) == 0


def test_session_cap_returns_429(make_client, fakes):
    client = make_client(max_sessions=2)
    create(client)
    sid = create(client)
    response = client.post("/sessions", json={"job_description": JD}, headers=AUTH)
    assert response.status_code == 429
    assert len(fakes["initial"]) == 2                       # the pipeline did not run for the rejected one
    client.delete(f"/sessions/{sid}", headers=AUTH)
    create(client)                                          # a freed slot can be reused


def test_ttl_eviction(make_client):
    client = make_client(session_ttl_min=10, max_sessions=1)
    old = create(client)
    client.clock.now += 9 * 60
    assert client.get(f"/sessions/{old}", headers=AUTH).status_code == 200   # refreshes last_used
    client.clock.now += 9 * 60
    assert client.get(f"/sessions/{old}", headers=AUTH).status_code == 200
    client.clock.now += 10 * 60 + 1
    assert client.get(f"/sessions/{old}", headers=AUTH).status_code == 404
    create(client)                                          # the expired session no longer takes the slot


def test_expired_session_frees_its_slot_for_create(make_client):
    client = make_client(session_ttl_min=1, max_sessions=1)
    create(client)
    assert client.post("/sessions", json={"job_description": JD}, headers=AUTH).status_code == 429
    client.clock.now += 61
    create(client)


def _run_in_thread(fn):
    out = {}
    thread = threading.Thread(target=lambda: out.setdefault("response", fn()))
    thread.start()
    return thread, out


def test_slot_is_claimed_before_the_pipeline_runs(make_client, monkeypatch):
    client = make_client(max_sessions=1)
    started, release = threading.Event(), threading.Event()

    def slow_initial(jd_text):
        started.set()
        release.wait(5)
        return agent_state()

    monkeypatch.setattr(matching_agent, "run_initial", slow_initial)
    thread, out = _run_in_thread(lambda: client.post("/sessions", json={"job_description": JD}, headers=AUTH))
    assert started.wait(5)
    assert client.post("/sessions", json={"job_description": JD}, headers=AUTH).status_code == 429
    release.set()
    thread.join(5)
    assert out["response"].status_code == 201


def test_turn_in_progress_returns_409(client, monkeypatch, fakes):
    sid = create(client)
    started, release = threading.Event(), threading.Event()
    real_turn = matching_agent.run_turn

    def slow_turn(state, message):
        started.set()
        release.wait(5)
        return real_turn(state, message)

    monkeypatch.setattr(matching_agent, "run_turn", slow_turn)
    thread, out = _run_in_thread(lambda: client.post(f"/sessions/{sid}/messages", json={"message": "a"}, headers=AUTH))
    assert started.wait(5)
    assert client.post(f"/sessions/{sid}/messages", json={"message": "b"}, headers=AUTH).status_code == 409
    assert client.delete(f"/sessions/{sid}", headers=AUTH).status_code == 409
    assert client.get(f"/sessions/{sid}", headers=AUTH).status_code == 200     # reading is allowed
    client.clock.now += 10 * 60 * 60                                           # far past the TTL
    assert client.get(f"/sessions/{sid}", headers=AUTH).status_code == 200     # not evicted mid-turn
    release.set()
    thread.join(5)
    assert out["response"].status_code == 200
    assert [m for _, m in fakes["turn"]] == ["a"]


# ---------------------------------------------------------------- errors

REAL_RUN_INITIAL = matching_agent.run_initial  # kept before the fixtures replace it


def _raise_llm_error(*args, **kwargs):
    try:
        raise RuntimeError("upstream said: secret-detail")
    except RuntimeError as cause:
        raise matching_agent.LLMError("LLM failed: secret-detail") from cause


def test_llm_error_on_turn_is_503_without_traceback(client, monkeypatch, caplog):
    sid = create(client)
    monkeypatch.setattr(matching_agent, "run_turn", _raise_llm_error)
    response = client.post(f"/sessions/{sid}/messages", json={"message": "hi"}, headers=AUTH)
    assert response.status_code == 503
    assert response.json() == {"detail": "The LLM service is unavailable; try again later."}
    assert "Traceback" not in response.text and "secret-detail" not in response.text
    assert client.get(f"/sessions/{sid}", headers=AUTH).json()["history"] == []   # state unchanged
    assert client.post(f"/sessions/{sid}/messages", json={"message": "hi"}, headers=AUTH).status_code == 503  # lock released


def test_llm_error_on_create_is_503_and_frees_the_slot(make_client, monkeypatch):
    client = make_client(max_sessions=1)
    monkeypatch.setattr(matching_agent, "run_initial", _raise_llm_error)
    response = client.post("/sessions", json={"job_description": JD}, headers=AUTH)
    assert response.status_code == 503 and "secret-detail" not in response.text
    assert len(client.store) == 0


def test_missing_llm_key_on_create_is_503_and_frees_the_slot(make_client, monkeypatch):
    client = make_client(max_sessions=1)
    monkeypatch.setattr(matching_agent, "run_initial", REAL_RUN_INITIAL)  # the real graph, no key
    monkeypatch.setattr(matching_agent, "_client", None)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    response = client.post("/sessions", json={"job_description": JD}, headers=AUTH)
    assert response.status_code == 503
    assert response.json() == {"detail": "The LLM service is unavailable; try again later."}
    assert len(client.store) == 0


def test_unexpected_error_is_500_without_traceback(client, monkeypatch, caplog):
    def boom(*a, **k):
        raise ValueError("internal secret-detail")
    monkeypatch.setattr(matching_agent, "run_initial", boom)
    with caplog.at_level(logging.ERROR, logger="api"):
        response = client.post("/sessions", json={"job_description": JD}, headers=AUTH)
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal error; see the server log."}
    assert "Traceback" not in response.text and "secret-detail" not in response.text
    assert "create_session failed" in caplog.text                      # details stay server-side


@pytest.mark.parametrize("kind", ["connect", "cohere-api"])
def test_embedding_errors_on_match_are_503(client, monkeypatch, kind):
    from cohere.core.api_error import ApiError
    error = (httpx.ConnectError("no route secret-detail") if kind == "connect"
             else ApiError(status_code=429, body="rate limited secret-detail"))

    def broken(*a, **k):
        raise error
    monkeypatch.setattr(job_matcher, "match", broken)
    response = client.post("/match", json={"query": "python"}, headers=AUTH)
    assert response.status_code == 503
    assert response.json() == {"detail": "The embedding service is unavailable; try again later."}
    assert "secret-detail" not in response.text


def test_logs_never_contain_jd_or_message_text(client, caplog):
    jd = JD + "\nUNIQUE-JD-MARKER"
    with caplog.at_level(logging.DEBUG):
        sid = client.post("/sessions", json={"job_description": jd}, headers=AUTH).json()["session_id"]
        client.post(f"/sessions/{sid}/messages", json={"message": "UNIQUE-MESSAGE-MARKER"}, headers=AUTH)
        client.post("/match", json={"query": "UNIQUE-QUERY-MARKER"}, headers=AUTH)
    # server-side loggers only (the test client logs its own request URLs)
    server_log = "\n".join(r.getMessage() for r in caplog.records if not r.name.startswith("httpx"))
    assert "turn: intent=compare" in server_log
    for marker in ("UNIQUE-JD-MARKER", "UNIQUE-MESSAGE-MARKER", "UNIQUE-QUERY-MARKER", sid, KEY):
        assert marker not in server_log


def test_access_log_redacts_session_ids(client):
    # uvicorn.access logs '%s - "%s %s HTTP/%s" %d' with the path as the third argument
    record = logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
                               ("1.2.3.4:5", "POST", "/sessions/V-u37NJrlFWi1U_a4X1ZZA/messages", "1.1", 200), None)
    for f in logging.getLogger("uvicorn.access").filters:
        f.filter(record)
    assert record.getMessage() == '1.2.3.4:5 - "POST /sessions/V-u37N…/messages HTTP/1.1" 200'
    assert api_main.redact_session_ids("/sessions/abcdefgh") == "/sessions/abcdef…"
    assert api_main.redact_session_ids("/sample-jds") == "/sample-jds"
