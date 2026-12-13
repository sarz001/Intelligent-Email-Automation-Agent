"""All tunable settings in one place. Override with environment variables."""
import os
from dataclasses import dataclass, field


def _env(name, default):
    return os.getenv(name, default)


@dataclass
class Settings:
    # Model
    base_model: str = field(default_factory=lambda: _env("MAILAGENT_BASE_MODEL", "microsoft/Phi-3-mini-4k-instruct"))
    adapters_path: str = field(default_factory=lambda: _env("MAILAGENT_ADAPTERS", "./phi3-mini-deadline-extractor-adapters"))

    # Google
    credentials_file: str = field(default_factory=lambda: _env("MAILAGENT_CREDENTIALS", "credentials.json"))
    token_file: str = field(default_factory=lambda: _env("MAILAGENT_TOKEN", "token.json"))
    timezone: str = field(default_factory=lambda: _env("MAILAGENT_TIMEZONE", "Asia/Kolkata"))

    # Local memory
    db_path: str = field(default_factory=lambda: _env("MAILAGENT_DB", "mailagent.db"))

    # Behaviour
    poll_seconds: int = 30
    max_attempts: int = 3            # after this many failures, escalate instead of retrying forever
    history_messages: int = 4        # earlier messages in a thread given to the model when drafting
    history_char_budget: int = 2500  # keeps the prompt inside Phi-3-mini's 4K-token context
    body_char_limit: int = 3000

    # Gmail labels
    label_processed: str = "AI-Processed"
    label_calendar: str = "AI-Calendar"
    label_draft: str = "AI-Draft"
    label_attention: str = "AI-Personal-Attention"

    @property
    def fetch_query(self) -> str:
        return f"is:unread -label:{self.label_processed} category:primary"
