"""In-memory session store: one agent state per session, a lock per session, TTL eviction and a cap.

Sessions live in this process only, so they are lost on restart and need a single worker."""
import secrets
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field


class SessionNotFound(Exception):
    pass


class SessionBusy(Exception):
    """Another request is running a turn on this session."""


class StoreFull(Exception):
    pass


@dataclass
class Session:
    id: str
    last_used: float
    state: dict | None = None  # None until the initial pipeline has finished
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


class SessionStore:
    def __init__(self, max_sessions, ttl_seconds, clock=time.monotonic):
        self.max_sessions = max_sessions
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._sessions = {}
        self._lock = threading.Lock()  # guards _sessions; never held while an agent turn runs

    def __len__(self):
        with self._lock:
            return len(self._sessions)

    def _evict_expired(self):
        """Caller holds self._lock. Sessions in the middle of a turn are never evicted."""
        cutoff = self._clock() - self.ttl_seconds
        for sid in [sid for sid, s in self._sessions.items() if s.last_used < cutoff and not s.lock.locked()]:
            del self._sessions[sid]

    def reserve(self):
        """Claims a slot for a new session before the slow initial pipeline runs, so concurrent
        creates cannot exceed the cap. The returned session's lock is held: pass it to activate()
        or discard()."""
        with self._lock:
            self._evict_expired()
            if len(self._sessions) >= self.max_sessions:
                raise StoreFull()
            session = Session(id=secrets.token_urlsafe(16), last_used=self._clock())
            session.lock.acquire()
            self._sessions[session.id] = session
            return session

    def activate(self, session, state):
        session.state = state
        session.last_used = self._clock()
        session.lock.release()

    def discard(self, session):
        with self._lock:
            self._sessions.pop(session.id, None)
        session.lock.release()

    def get(self, session_id):
        """Returns a ready session and refreshes its TTL. Reading needs no lock: a turn works on a
        copy and replaces session.state in one assignment when it finishes."""
        with self._lock:
            self._evict_expired()
            session = self._sessions.get(session_id)
            if session is None or session.state is None:
                raise SessionNotFound()
            session.last_used = self._clock()
            return session

    @contextmanager
    def turn(self, session_id):
        """Holds the session's lock for one turn; SessionBusy if another turn is running."""
        session = self.get(session_id)
        if not session.lock.acquire(blocking=False):
            raise SessionBusy()
        try:
            yield session
        finally:
            session.last_used = self._clock()
            session.lock.release()

    def delete(self, session_id):
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None or session.state is None:
                raise SessionNotFound()
            if session.lock.locked():
                raise SessionBusy()
            del self._sessions[session_id]
