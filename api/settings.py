"""API settings, read once from the environment when the app is created."""
import os
from dataclasses import dataclass


class SettingsError(RuntimeError):
    """A required setting is missing or a value is invalid. Raised at startup."""


def _positive_int(env, name, default):
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        raise SettingsError(f"{name} must be a whole number, got {raw!r}") from None
    if value <= 0:
        raise SettingsError(f"{name} must be greater than 0, got {value}")
    return value


@dataclass(frozen=True)
class Settings:
    api_key: str
    max_sessions: int = 50
    session_ttl_min: int = 60
    max_jd_chars: int = 20000
    max_message_chars: int = 2000

    def __repr__(self):  # never print the key
        return (f"Settings(api_key=***, max_sessions={self.max_sessions}, "
                f"session_ttl_min={self.session_ttl_min}, max_jd_chars={self.max_jd_chars}, "
                f"max_message_chars={self.max_message_chars})")

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        api_key = (env.get("API_KEY") or "").strip()
        if not api_key:
            raise SettingsError(
                "API_KEY is not set. Set it to a long random string (for example the output of "
                "`python3 -c \"import secrets; print(secrets.token_urlsafe(32))\"`); clients send "
                "it in the X-API-Key header.")
        return cls(
            api_key=api_key,
            max_sessions=_positive_int(env, "MAX_SESSIONS", cls.max_sessions),
            session_ttl_min=_positive_int(env, "SESSION_TTL_MIN", cls.session_ttl_min),
            max_jd_chars=_positive_int(env, "MAX_JD_CHARS", cls.max_jd_chars),
            max_message_chars=_positive_int(env, "MAX_MESSAGE_CHARS", cls.max_message_chars),
        )
