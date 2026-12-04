"""Translation orchestration tests; mock model inference, not quality metrics."""
import pytest
from translation import localization as loc


@pytest.fixture(autouse=True)
def clear_cache():
    loc.cached_translate.cache_clear()
    yield
    loc.cached_translate.cache_clear()


def test_target_fields_are_reused(monkeypatch):
    def fail(*args):
        pytest.fail("Existing target-language fields must not invoke inference")
    monkeypatch.setattr(loc, "translate_text", fail)
    assert loc.localize_fields({"title_en": "School", "description_en": "Books"}, "en-US") == {
        "title": "School", "description": "Books"
    }


def test_fallback_and_cache(monkeypatch):
    calls = []
    def infer(text, src, tgt):
        calls.append((text, src, tgt))
        return f"{tgt}:{text}"
    monkeypatch.setattr(loc, "translate_text", infer)
    doc = {"title_fr": "École", "description_fr": "Livres"}
    assert loc.localize_fields(doc, "ar") == {"title": "ar:École", "description": "ar:Livres"}
    loc.localize_fields(doc, "ar")
    assert len(calls) == 2


def test_pretranslation(monkeypatch):
    monkeypatch.setattr(loc, "translate_text", lambda text, src, tgt: f"{tgt}:{text}")
    result = loc.pretranslate_fields({"title_fr": "École", "description_fr": "Livres"})
    assert set(result) == {f"{field}_{lang}" for field in ("title", "description") for lang in ("fr", "en", "ar")}
    assert result["title_fr"] == "École"
    assert result["title_en"] == "en:École"


def test_invalid_language():
    with pytest.raises(ValueError):
        loc.normalize_language("de")
