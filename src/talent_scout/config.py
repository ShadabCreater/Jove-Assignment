"""Configuration and LLM provider factory with retry/fallback support."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Any, Literal, TypeVar

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

ProviderName = Literal["gemini", "openai", "anthropic"]


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = Field(default="gemini")
    gemini_api_key: str | None = Field(default=None)
    gemini_model: str = Field(default="gemini-3.5-flash-lite")

    openai_api_key: str | None = Field(default=None)
    openai_model: str = Field(default="gpt-4o-mini")

    anthropic_api_key: str | None = Field(default=None)
    anthropic_model: str = Field(default="claude-3-5-sonnet-latest")

    llm_fallback_provider: str | None = Field(default=None)

    adzuna_app_id: str | None = Field(default=None)
    adzuna_app_key: str | None = Field(default=None)
    allow_public_fallback_jobs: bool = Field(default=True)

    min_postings_threshold: int = Field(default=15)
    default_target_postings: int = Field(default=60)
    batch_size: int = Field(default=50)
    store_file_path: str = Field(default=".talent_scout_memory.json")

    def available_llm_providers(self) -> list[ProviderName]:
        """Return providers whose API keys appear configured (not placeholder text)."""
        providers: list[ProviderName] = []
        if _is_real_key(self.gemini_api_key):
            providers.append("gemini")
        if _is_real_key(self.openai_api_key):
            providers.append("openai")
        if _is_real_key(self.anthropic_api_key):
            providers.append("anthropic")
        return providers

    def has_adzuna_credentials(self) -> bool:
        """Check whether Adzuna API credentials are configured."""
        return _is_real_key(self.adzuna_app_id) and _is_real_key(self.adzuna_app_key)


def _is_real_key(value: str | None) -> bool:
    if not value:
        return False
    stripped = value.strip()
    if not stripped:
        return False
    lowered = stripped.lower()
    return not (
        lowered.startswith("your_")
        or lowered.endswith("_here")
        or lowered in {"changeme", "none", "null", "placeholder"}
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache runtime settings from .env and process environment."""
    load_dotenv(override=False)
    cfg = Settings()
    if os.environ.get("VERCEL") and cfg.store_file_path == ".talent_scout_memory.json":
        cfg.store_file_path = "/tmp/.talent_scout_memory.json"
    return cfg


def clear_settings_cache() -> None:
    """Clear cached settings (useful in tests or after editing .env)."""
    get_settings.cache_clear()


def _create_chat_model(
    provider: ProviderName,
    settings: Settings,
    temperature: float = 0.1,
    model_override: str | None = None,
) -> BaseChatModel:
    if provider == "gemini":
        if not _is_real_key(settings.gemini_api_key):
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Get a free key at "
                "https://aistudio.google.com/apikey and set it in .env."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_override or settings.gemini_model,
            google_api_key=settings.gemini_api_key,
            temperature=temperature,
            max_retries=2,
        )

    if provider == "openai":
        if not _is_real_key(settings.openai_api_key):
            raise RuntimeError("OPENAI_API_KEY is not configured in .env.")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_override or settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=temperature,
            max_retries=2,
        )

    if provider == "anthropic":
        if not _is_real_key(settings.anthropic_api_key):
            raise RuntimeError("ANTHROPIC_API_KEY is not configured in .env.")
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model_override or settings.anthropic_model,
            api_key=settings.anthropic_api_key,
            temperature=temperature,
            max_retries=2,
        )

    raise ValueError(f"Unsupported LLM provider: {provider}")


def resolve_provider(settings: Settings) -> ProviderName:
    """Resolve primary provider, falling back to any configured key if primary is absent."""
    preferred = settings.llm_provider.strip().lower()
    available = settings.available_llm_providers()
    if preferred in available:
        return preferred  # type: ignore[return-value]
    if available:
        logger.info("Preferred provider %s unavailable; using %s.", preferred, available[0])
        return available[0]
    if preferred in {"gemini", "openai", "anthropic"}:
        return preferred  # type: ignore[return-value]
    return "gemini"


def build_llm(settings: Settings | None = None, temperature: float = 0.1) -> BaseChatModel:
    """Build primary LLM client configured from settings."""
    cfg = settings or get_settings()
    provider = resolve_provider(cfg)
    return _create_chat_model(provider, cfg, temperature=temperature)


def build_fallback_llm(
    settings: Settings | None = None, temperature: float = 0.1
) -> BaseChatModel | None:
    """Build an optional fallback LLM client (cross-provider or secondary Gemini model)."""
    cfg = settings or get_settings()
    primary = resolve_provider(cfg)
    available = cfg.available_llm_providers()

    explicit = (cfg.llm_fallback_provider or "").strip().lower()
    if explicit in available and explicit != primary:
        return _create_chat_model(explicit, cfg, temperature=temperature)  # type: ignore[arg-type]

    for candidate in available:
        if candidate != primary:
            return _create_chat_model(candidate, cfg, temperature=temperature)

    if primary == "gemini" and _is_real_key(cfg.gemini_api_key):
        alt_model = (
            "gemini-3.5-flash"
            if cfg.gemini_model == "gemini-3.5-flash-lite"
            else "gemini-3.5-flash-lite"
        )
        return _create_chat_model("gemini", cfg, temperature=temperature, model_override=alt_model)
    return None


def _build_structured_candidates(model: BaseChatModel, schema: type[T]) -> list[Any]:
    """Build structured-output runnables, preferring Gemini native json_mode first."""
    if model.__class__.__name__ == "ChatGoogleGenerativeAI":
        candidates: list[Any] = []
        for kwargs in ({"method": "json_mode"}, {}):
            try:
                candidates.append(model.with_structured_output(schema, **kwargs))
            except Exception as exc:
                logger.debug("Could not bind structured output with %s: %s", kwargs, exc)
        return candidates or [model.with_structured_output(schema)]
    return [model.with_structured_output(schema)]


def invoke_structured(
    llm: BaseChatModel,
    schema: type[T],
    messages: list[BaseMessage] | list[dict[str, Any]],
    fallback_llm: BaseChatModel | None = None,
    max_attempts: int = 2,
) -> T:
    """Invoke structured output with retries and optional fallback model on parse failure."""
    last_error: Exception | None = None
    models: list[BaseChatModel] = [llm]
    if fallback_llm is not None:
        models.append(fallback_llm)

    for model in models:
        for structured in _build_structured_candidates(model, schema):
            for attempt in range(1, max_attempts + 1):
                try:
                    result = structured.invoke(messages)
                    if isinstance(result, schema):
                        return result
                    if isinstance(result, dict):
                        return schema.model_validate(result)
                    raise TypeError(f"Unexpected structured output type: {type(result)}")
                except Exception as exc:
                    last_error = exc
                    logger.warning(
                        "Structured output attempt %d/%d failed for %s: %s",
                        attempt,
                        max_attempts,
                        schema.__name__,
                        exc,
                    )

    assert last_error is not None
    raise last_error


def get_runtime_health(settings: Settings | None = None) -> dict[str, Any]:
    """Return non-secret configuration diagnostics for UI/CLI startup checks."""
    cfg = settings or get_settings()
    available_llms = cfg.available_llm_providers()
    return {
        "llm_configured": len(available_llms) > 0,
        "active_llm_provider": resolve_provider(cfg) if available_llms else None,
        "available_llm_providers": available_llms,
        "adzuna_configured": cfg.has_adzuna_credentials(),
        "public_fallback_enabled": cfg.allow_public_fallback_jobs,
        "env_file_exists": os.path.exists(".env"),
    }
