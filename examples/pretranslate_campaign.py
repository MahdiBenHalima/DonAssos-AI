"""Run actual pretrained neural translation on fictional campaign text.

Usage: python -m examples.pretranslate_campaign
Requires network/model cache. No private data or database connection.
"""
import json
from translation.localization import pretranslate_fields

if __name__ == "__main__":
    example = {"title_fr": "Soutien scolaire", "description_fr": "Fournir des livres à des élèves."}
    print(json.dumps(pretranslate_fields(example), ensure_ascii=False, indent=2))
