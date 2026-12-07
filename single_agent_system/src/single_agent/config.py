"""Environment-based configuration for the agent CLI."""

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    model: str
    max_steps: int
    user_id: str

    @classmethod
    def from_env(cls) -> "Settings":
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is required. Set it in your shell before starting."
            )

        base_url = os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        ).strip().rstrip("/")
        if not base_url.startswith(("https://", "http://")):
            raise ValueError("OPENAI_BASE_URL must start with http:// or https://.")

        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip()
        if not model:
            raise ValueError("OPENAI_MODEL must not be empty.")

        raw_max_steps = os.environ.get("AGENT_MAX_STEPS", "8")
        try:
            max_steps = int(raw_max_steps)
        except ValueError as exc:
            raise ValueError("AGENT_MAX_STEPS must be an integer from 1 to 20.") from exc
        if not 1 <= max_steps <= 20:
            raise ValueError("AGENT_MAX_STEPS must be an integer from 1 to 20.")

        user_id = os.environ.get("AGENT_USER_ID", "local-user").strip()
        if not user_id or len(user_id) > 100:
            raise ValueError("AGENT_USER_ID must contain 1 to 100 characters.")

        return cls(api_key, base_url, model, max_steps, user_id)
