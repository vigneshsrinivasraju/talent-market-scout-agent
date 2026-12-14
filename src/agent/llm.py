"""Create the configured chat model from validated settings."""

from langchain_core.language_models.chat_models import BaseChatModel

from .config import Settings, load_settings


def create_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """Build a deterministic Google or OpenAI model for graph nodes."""
    active_settings = settings or load_settings()

    if active_settings.llm_provider == "google":
        # Import only the selected provider so the factory stays easy to follow.
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=active_settings.llm_model,
            google_api_key=active_settings.llm_api_key,
            temperature=0,
        )

    if active_settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=active_settings.llm_model,
            api_key=active_settings.llm_api_key,
            temperature=0,
        )

    # load_settings validates the provider, but keep this guard for manual Settings.
    raise ValueError("Unsupported LLM provider. Set LLM_PROVIDER to 'google' or 'openai'.")
