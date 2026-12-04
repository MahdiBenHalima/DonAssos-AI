"""AI-only extraction of DonAssos multilingual campaign localization.

The private application used per-organization translation caching and
pretranslation, and language-aware campaign fields. This public adaptation
combines those patterns without importing campaign CRUD or user data.
"""
from functools import lru_cache
from typing import Mapping

SUPPORTED_LANGS = frozenset({"fr", "en", "ar"})


def translate_text(text: str, source: str, target: str) -> str:
    # Lazy import permits lightweight tests and avoids model loading on import.
    from .i18n_router import translate_text as infer
    return infer(text, source, target)


@lru_cache(maxsize=2048)
def cached_translate(text: str, source: str, target: str) -> str:
    """Cache successful neural translations by text and language pair."""
    return translate_text(text, source, target)


def normalize_language(value: str | None) -> str:
    if not value:
        return "en"
    lang = value.split(",", 1)[0].split("-", 1)[0].strip().lower()
    if lang not in SUPPORTED_LANGS:
        raise ValueError(f"Unsupported language: {lang}")
    return lang


def localize_fields(document: Mapping[str, object], target: str) -> dict[str, str]:
    """Prefer target-language fields; otherwise infer source and translate.

    Unlike the private campaign endpoint, never return a different-language
    fallback as if it were a successful translation.
    """
    target = normalize_language(target)
    result: dict[str, str] = {}
    for field in ("title", "description"):
        existing = document.get(f"{field}_{target}")
        if isinstance(existing, str) and existing.strip():
            result[field] = existing.strip()
            continue
        for source in ("fr", "en", "ar"):
            value = document.get(f"{field}_{source}")
            if isinstance(value, str) and value.strip():
                result[field] = cached_translate(value.strip(), source, target)
                break
        else:
            value = document.get(field)
            source = normalize_language(str(document.get("lang") or "fr"))
            result[field] = cached_translate(value.strip(), source, target) if isinstance(value, str) and value.strip() else ""
    return result


def pretranslate_fields(document: Mapping[str, object]) -> dict[str, str]:
    """Precompute all supported language variants using the real NLP model."""
    return {
        f"{field}_{language}": text
        for language in sorted(SUPPORTED_LANGS)
        for field, text in localize_fields(document, language).items()
    }
