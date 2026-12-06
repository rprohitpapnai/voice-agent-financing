"""Configuration loader for the CARS24 AI Voice Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT_PATH = PROJECT_ROOT / "prompts" / "system.md"


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    deepgram_api_key: str
    google_api_key: str
    cartesia_api_key: str
    gemini_model: str = "gemini-3.5-flash-lite"
    deepgram_model: str = "nova-3"
    deepgram_language: str = "multi"
    cartesia_voice_id: str = "db6b0ed5-d5d3-463d-ae85-518a07d3c2b4"
    cartesia_model: str | None = None
    vad_confidence: float = 0.7
    vad_start_secs: float = 0.2
    vad_stop_secs: float = 0.6
    vad_min_volume: float = 0.6
    greeting_text: str = (
        "Hello! Welcome to CARS24 car financing assistance. "
        "I can help you understand financing options and the documents you may need. "
        "Which car or price range are you considering today?"
    )
    default_illustrative_interest_rate: float = 10.0
    default_illustrative_tenure_months: int = 60
    database_path: str = ".local_data/cars24_voice_agent.db"
    account_aggregator_enabled: bool = False
    aa_fiu_id: str = ""
    aa_partner: str = ""
    aa_redirect_url: str = ""
    system_prompt: str = ""

    def validate(self) -> None:
        """Validate that all required API keys are configured."""
        missing: list[str] = []
        if not self.deepgram_api_key or self.deepgram_api_key.startswith("your_"):
            missing.append("DEEPGRAM_API_KEY")
        if not self.google_api_key or self.google_api_key.startswith("your_"):
            missing.append("GOOGLE_API_KEY")
        if not self.cartesia_api_key or self.cartesia_api_key.startswith("your_"):
            missing.append("CARTESIA_API_KEY")

        if missing:
            keys_str = ", ".join(missing)
            raise ValueError(
                f"Missing required environment variable(s): {keys_str}. "
                "Copy .env.example to .env and set your API keys."
            )


def load_system_prompt(path: Path = SYSTEM_PROMPT_PATH) -> str:
    """Read the CARS24 system prompt from disk."""
    if not path.exists():
        raise FileNotFoundError(f"System prompt file not found at {path}")
    return path.read_text(encoding="utf-8").strip()


def get_settings() -> Settings:
    """Load environment variables and return a Settings instance."""
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    return Settings(
        deepgram_api_key=os.getenv("DEEPGRAM_API_KEY", "").strip(),
        google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
        cartesia_api_key=os.getenv("CARTESIA_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        deepgram_model=os.getenv("DEEPGRAM_MODEL", "nova-3").strip(),
        deepgram_language=os.getenv("DEEPGRAM_LANGUAGE", "multi").strip(),
        cartesia_voice_id=os.getenv(
            "CARTESIA_VOICE_ID", "db6b0ed5-d5d3-463d-ae85-518a07d3c2b4"
        ).strip(),
        cartesia_model=os.getenv("CARTESIA_MODEL", "").strip() or None,
        vad_confidence=float(os.getenv("VAD_CONFIDENCE", "0.7")),
        vad_start_secs=float(os.getenv("VAD_START_SECS", "0.2")),
        vad_stop_secs=float(os.getenv("VAD_STOP_SECS", "0.6")),
        vad_min_volume=float(os.getenv("VAD_MIN_VOLUME", "0.6")),
        greeting_text=os.getenv(
            "GREETING_TEXT",
            "Hello! Welcome to CARS24 car financing assistance. "
            "I can help you understand financing options and the documents you may need. "
            "Which car or price range are you considering today?",
        ).strip(),
        default_illustrative_interest_rate=float(
            os.getenv("DEFAULT_ILLUSTRATIVE_INTEREST_RATE", "10.0")
        ),
        default_illustrative_tenure_months=int(
            os.getenv("DEFAULT_ILLUSTRATIVE_TENURE_MONTHS", "60")
        ),
        database_path=os.getenv(
            "DATABASE_PATH", ".local_data/cars24_voice_agent.db"
        ).strip(),
        account_aggregator_enabled=os.getenv(
            "AA_ENABLED", "false"
        ).strip().lower()
        in ("1", "true", "yes"),
        aa_fiu_id=os.getenv("AA_FIU_ID", "").strip(),
        aa_partner=os.getenv("AA_PARTNER", "").strip(),
        aa_redirect_url=os.getenv("AA_REDIRECT_URL", "").strip(),
        system_prompt=load_system_prompt(),
    )
