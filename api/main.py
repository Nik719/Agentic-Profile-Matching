"""FastAPI service for the matching agent.

Start from the repo root with one worker (sessions are in memory):
    uvicorn api.main:create_app --factory --workers 1 --host 0.0.0.0 --port 8000

Endpoints are plain `def`, so FastAPI runs them in its threadpool; an agent turn blocks its
thread for as long as the LLM calls take (often 1-2 minutes).
Logs carry session-id prefixes, lengths, intents and timings, never JD, message or resume text.
"""
import logging
import re
import secrets
import time
from pathlib import Path

import httpx
from cohere.core.api_error import ApiError as CohereApiError
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

import matching_agent
from rag_engine import job_matcher
from rag_engine.models import Requirements

from .schemas import (CandidateOut, CreateSessionRequest, Health, MatchRequest, MatchResponse,
                      MessageRequest, RequirementsOut, SampleJD, SessionDetail, SessionOut, TurnOut)
from .sessions import SessionBusy, SessionNotFound, SessionStore, StoreFull
from .settings import Settings

logger = logging.getLogger("api")

JD_DIR = Path("job_descriptions")


def indexed_resume_count():
    """Distinct resumes in the Chroma collection (it holds one item per resume section).
    Reads metadata only: no Cohere or LLM call."""
    metadatas = job_matcher._get_collection().get(include=["metadatas"])["metadatas"] or []
    return len({m.get("filepath") for m in metadatas if m})


def _sid(session_id):
    return session_id[:6] + "…"  # enough to follow a session in the logs


def _too_long(field, limit):
    """A 422 in the same shape as FastAPI's own validation errors."""
    return HTTPException(422, detail=[{"type": "string_too_long", "loc": ["body", field],
                                       "msg": f"String should have at most {limit} characters"}])


_SESSION_PATH = re.compile(r"(/sessions/)[^/?\s]+")


def redact_session_ids(text):
    """'/sessions/<id>/messages' -> '/sessions/<6 chars>…/messages' for log lines."""
    return _SESSION_PATH.sub(lambda m: m.group(1) + _sid(m.group(0)[len(m.group(1)):]), text)


class _RedactSessionIds(logging.Filter):
    """uvicorn's access log prints the request path, which holds the full session id."""

    def filter(self, record):
        if isinstance(record.args, tuple):
            record.args = tuple(redact_session_ids(a) if isinstance(a, str) else a for a in record.args)
        return True


def _install_access_log_filter():
    access_log = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, _RedactSessionIds) for f in access_log.filters):
        access_log.addFilter(_RedactSessionIds())


def _call_upstream(what, fn, *args, **kwargs):
    """Runs agent or retrieval code and turns failures into short HTTP errors. Details go to the
    server log only; the client never sees a traceback or upstream error text."""
    try:
        return fn(*args, **kwargs)
    except matching_agent.LLMConfigError:
        logger.error("%s: LLM unavailable (OPENROUTER_API_KEY is not set)", what)
        raise HTTPException(503, detail="The LLM service is unavailable; try again later.") from None
    except matching_agent.LLMError as error:
        logger.warning("%s: LLM unavailable (%s)", what, type(error.__cause__ or error).__name__)
        raise HTTPException(503, detail="The LLM service is unavailable; try again later.") from None
    except (CohereApiError, httpx.TransportError) as error:
        logger.warning("%s: embedding service unavailable (%s)", what, type(error).__name__)
        raise HTTPException(503, detail="The embedding service is unavailable; try again later.") from None
    except Exception:
        logger.exception("%s failed", what)
        raise HTTPException(500, detail="Internal error; see the server log.") from None


def _requirements(state):
    req = Requirements.from_agent_dict(state.get("requirements"))
    return RequirementsOut(must_have_skills=req.must_have_skills,
                           nice_to_have_skills=req.nice_to_have_skills,
                           min_years_experience=req.min_years)


def _candidates(state):
    out = []
    for c in state.get("candidate_shortlist") or []:
        verdict = c.get("final_verdict")
        out.append(CandidateOut(
            name=c.get("candidate_name", "Unknown"),
            score=c.get("match_score", 0),
            matched_skills=c.get("matched_skills") or [],
            report=c.get("detailed_report"),
            recommendation=verdict if isinstance(verdict, dict) else None,
        ))
    return out


def create_app(settings=None, store=None):
    """Builds the app. Without settings they are read from the environment, which raises
    SettingsError (and stops uvicorn) when API_KEY is missing."""
    if settings is None:
        settings = Settings.from_env()
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if store is None:  # not `store or ...`: an empty store is falsy (it has __len__)
        store = SessionStore(settings.max_sessions, settings.session_ttl_min * 60)
    _install_access_log_filter()
    expected_key = settings.api_key.encode()

    def require_api_key(x_api_key: str | None = Header(default=None)):
        if x_api_key is None or not secrets.compare_digest(x_api_key.encode(), expected_key):
            raise HTTPException(401, detail="Missing or invalid API key (X-API-Key header).")

    app = FastAPI(title="Agentic Profile Matching API", version="1.0")
    app.state.settings = settings
    app.state.store = store

    @app.exception_handler(RequestValidationError)
    def validation_error(request: Request, exc: RequestValidationError):
        # FastAPI's default echoes the rejected input back; drop it so a 20k-char JD is not returned
        errors = [{k: v for k, v in e.items() if k in ("type", "loc", "msg")} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.get("/health", response_model=Health)
    def health():
        try:
            count = indexed_resume_count()
        except Exception as error:
            logger.warning("health: vector store unavailable (%s)", type(error).__name__)
            return JSONResponse(status_code=503, content={"status": "unavailable", "indexed_resumes": 0})
        return Health(status="ok", indexed_resumes=count)

    api = APIRouter(dependencies=[Depends(require_api_key)])

    @api.post("/match", response_model=MatchResponse)
    def match(body: MatchRequest):
        if len(body.query) > settings.max_jd_chars:
            raise _too_long("query", settings.max_jd_chars)
        requirements = Requirements(must_have_skills=body.must_have_skills, min_years=body.min_years)
        started = time.monotonic()
        matches = _call_upstream("match", job_matcher.match, body.query, requirements,
                                 mode=body.mode, top_k=body.top_k)
        logger.info("match: mode=%s top_k=%d query_len=%d results=%d in %.1fs", body.mode, body.top_k,
                    len(body.query), len(matches), time.monotonic() - started)
        return MatchResponse(matches=matches)

    @api.get("/sample-jds", response_model=list[SampleJD])
    def sample_jds():
        return [SampleJD(name=p.name, text=p.read_text(encoding="utf-8"))
                for p in sorted(JD_DIR.glob("*.txt"))]

    @api.post("/sessions", response_model=SessionOut, status_code=201)
    def create_session(body: CreateSessionRequest):
        if len(body.job_description) > settings.max_jd_chars:
            raise _too_long("job_description", settings.max_jd_chars)
        try:
            session = store.reserve()
        except StoreFull:
            raise HTTPException(429, detail="Session limit reached; delete a session or try again later.") from None
        started = time.monotonic()
        try:
            state = _call_upstream("create_session", matching_agent.run_initial, body.job_description)
        except BaseException:
            store.discard(session)
            raise
        store.activate(session, state)
        logger.info("session %s created: jd_len=%d candidates=%d in %.1fs", _sid(session.id),
                    len(body.job_description), len(state.get("candidate_shortlist") or []),
                    time.monotonic() - started)
        return SessionOut(session_id=session.id, requirements=_requirements(state),
                          candidates=_candidates(state))

    @api.post("/sessions/{session_id}/messages", response_model=TurnOut)
    def send_message(session_id: str, body: MessageRequest):
        if len(body.message) > settings.max_message_chars:
            raise _too_long("message", settings.max_message_chars)
        try:
            with store.turn(session_id) as session:
                started = time.monotonic()
                state, result = _call_upstream("turn", matching_agent.run_turn, session.state, body.message)
                session.state = state
        except SessionNotFound:
            raise HTTPException(404, detail="Session not found (it may have expired).") from None
        except SessionBusy:
            raise HTTPException(409, detail="A turn is already running for this session; wait for it to finish.") from None
        logger.info("session %s turn: intent=%s message_len=%d in %.1fs", _sid(session_id),
                    result.intent, len(body.message), time.monotonic() - started)
        return TurnOut(session_id=session_id, intent=result.intent, reply=result.reply,
                       requirements=_requirements(state), candidates=_candidates(state))

    @api.get("/sessions/{session_id}", response_model=SessionDetail)
    def get_session(session_id: str):
        try:
            state = store.get(session_id).state
        except SessionNotFound:
            raise HTTPException(404, detail="Session not found (it may have expired).") from None
        return SessionDetail(session_id=session_id, requirements=_requirements(state),
                             candidates=_candidates(state),
                             history=state.get("conversation_history") or [])

    @api.delete("/sessions/{session_id}", status_code=204)
    def delete_session(session_id: str):
        try:
            store.delete(session_id)
        except SessionNotFound:
            raise HTTPException(404, detail="Session not found (it may have expired).") from None
        except SessionBusy:
            raise HTTPException(409, detail="A turn is running for this session; delete it afterwards.") from None
        logger.info("session %s deleted", _sid(session_id))

    app.include_router(api)
    return app
