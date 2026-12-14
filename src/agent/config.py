"""Load the API credentials and model name from the local environment file."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """The settings the agent needs to call Adzuna and an LLM."""

    adzuna_app_id: str
    adzuna_app_key: str
    llm_api_key: str
    llm_model: str
    llm_provider: str = "google"


def load_settings() -> Settings:
    """Read required settings and explain exactly what is missing."""
    # Anchor .env to the project root so the runner works from any directory.
    env_path = Path(__file__).resolve().parents[2] / ".env"
    load_dotenv(env_path)

    names = (
        "ADZUNA_APP_ID",
        "ADZUNA_APP_KEY",
        "LLM_API_KEY",
        "LLM_MODEL",
    )
    values = {name: os.getenv(name, "").strip() for name in names}
    # Google Gemini is the default because the assessment runner can use an AI Studio key.
    llm_provider = os.getenv("LLM_PROVIDER", "google").strip().lower() or "google"
    missing = [name for name, value in values.items() if not value]

    if missing:
        missing_list = ", ".join(missing)
        raise RuntimeError(
            f"Missing required setting(s): {missing_list}. "
            "Copy .env.example to .env and fill in each value."
        )

    # Non-empty template strings look set to dotenv but are not usable credentials.
    placeholders = [
        name
        for name, value in values.items()
        if value.lower().startswith(("your_", "replace_", "placeholder"))
    ]
    if placeholders:
        placeholder_list = ", ".join(placeholders)
        raise RuntimeError(
            f"Placeholder value(s) remain in .env: {placeholder_list}. "
            "Replace them with real Adzuna and LLM API credentials."
        )

    if llm_provider not in {"google", "openai"}:
        raise RuntimeError("LLM_PROVIDER must be either 'google' or 'openai'.")
    if any(character.isspace() for character in values["LLM_MODEL"]):
        raise RuntimeError(
            "LLM_MODEL must be a model ID, not a provider name. "
            "For Google AI Studio, use a model ID such as 'gemini-3.8-flash'."
        )

    return Settings(
        adzuna_app_id=values["ADZUNA_APP_ID"],
        adzuna_app_key=values["ADZUNA_APP_KEY"],
        llm_api_key=values["LLM_API_KEY"],
        llm_model=values["LLM_MODEL"],
        llm_provider=llm_provider,
    )
