# DonAssos AI — Hybrid Campaign Recommendation & Multilingual Neural Translation

**Recommendation Systems · Applied Machine Learning · Natural Language Processing · FastAPI**

[![AI tests](https://github.com/MahdiBenHalima/DonAssos-AI/actions/workflows/ai-tests.yml/badge.svg)](https://github.com/MahdiBenHalima/DonAssos-AI/actions/workflows/ai-tests.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Hugging%20Face-FFD21E)
![PyTorch](https://img.shields.io/badge/PyTorch-Inference-EE4C2C?logo=pytorch&logoColor=white)
![API](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Database](https://img.shields.io/badge/Database-MongoDB-47A248?logo=mongodb&logoColor=white)

An AI engineering project developed during my internship at **IT-BAFA**, supporting a donation platform that connects donors with associations and fundraising campaigns. It combines a **hybrid personalized recommendation engine**, a **multilingual neural translation pipeline**, and a focused API for integrating these capabilities.

This public repository contains the actual AI algorithms extracted from the original application, with portability fixes, reproducible tests and a standalone integration layer. The Flutter client, authentication, payments and business backend are outside its scope.

## At a glance

| Personalized recommendations | Multilingual NLP | AI service integration |
| --- | --- | --- |
| TF-IDF, cosine similarity and user-based collaborative filtering | French, English and Arabic text localization | FastAPI, Pydantic and asynchronous MongoDB access |
| Weighted interaction signals, recency and popularity | Pretrained Helsinki-NLP OPUS-MT models with PyTorch inference | Event ingestion, index refresh and Top-N ranking |
| Hybrid scoring and MMR diversity reranking | Cached translation and multilingual field precomputation | Ranking tests, isolated MongoDB integration and GitHub Actions |

## Engineering problem

A donation platform needs to help users discover relevant campaigns while avoiding repetitive suggestions. It must also make campaign descriptions accessible across languages without translating every field repeatedly.

DonAssos addresses these challenges through two independent AI workflows:

- **Personalized discovery:** infer user interests from campaign metadata and interaction histories, combine collaborative and content-based relevance, and diversify the resulting recommendations.
- **Multilingual accessibility:** use pretrained neural translation and reuse existing localized or cached content when possible.

The recommender is a hybrid of classical information retrieval and collaborative filtering methods. The translation module performs neural inference, not custom model training.

## My technical contributions

- Implemented TF-IDF campaign indexing and cosine-based user profiling.
- Built a sparse user–item interaction matrix and user-based collaborative filtering.
- Combined event weighting, time decay and campaign popularity into a hybrid ranking strategy.
- Integrated Maximal Marginal Relevance (MMR) to balance relevance and diversity.
- Integrated multilingual sequence-to-sequence translation with automatic device selection, model reuse and beam-search decoding.
- Extracted the original language-field selection, translation caching and pretranslation patterns into a reusable AI localization module.
- Exposed the AI components through focused FastAPI endpoints and asynchronous MongoDB integration.

## System architecture

```mermaid
flowchart TD
    A["Approved campaign documents"] --> B["TF-IDF content index"]
    C["User interaction events"] --> D["Weighted temporal signals"]
    B --> E["Content similarity"]
    D --> E
    D --> F["User-based collaborative filtering"]
    D --> G["Popularity scoring"]
    E --> H["Hybrid ranking"]
    F --> H
    G --> H
    H --> I["MMR diversity reranking"]
    I --> J["Top-N recommendations"]
```

```mermaid
flowchart TD
    A["Campaign title and description"] --> B{"Target language available?"}
    B -->|Yes| C["Reuse localized text"]
    B -->|No| D{"Cached translation?"}
    D -->|Yes| C
    D -->|No| E["Tokenizer and OPUS-MT model"]
    E --> F["PyTorch beam-search inference"]
    F --> G["Cache successful translation"]
    G --> C
```

The recommendation engine reads the original MongoDB collection schema. The localization helper can also run independently of the database.

## 1. Hybrid recommendation engine

### Campaign representation

Approved campaign titles, descriptions and tags are combined into text documents and transformed into sparse TF-IDF vectors.

| Parameter | Public implementation |
| --- | --- |
| Text features | Title, description, tags |
| N-grams | Unigrams and bigrams |
| Maximum vocabulary | 100,000 features |
| Minimum document frequency | 1 (portable public configuration) |
| Candidate filters | Approved campaigns, optional language, optional exclusion of seen items |

TF-IDF measures lexical relevance, not neural semantic similarity. The content index can be refreshed when campaign data changes.

**Implementation:** [Content indexing](recommendation/content_similarity.py)

### Behavioral signals and temporal weighting

User interactions receive explicit weights:

| Interaction | Base weight |
| --- | ---: |
| Campaign view | 0.2 |
| Favorite | 0.7 |
| Donation initiated | 0.5 |
| Completed donation | 2.0 |

Views shorter than five seconds are excluded from weighted profile, collaborative and popularity calculations.

```text
weight(event) = base_weight × exp(−0.05 × elapsed_days)
user_profile  = weighted mean of interacted campaign vectors
```

A cosine similarity score compares the resulting user profile against candidate campaign vectors.

**Implementation:** [Event signals](recommendation/signals.py) · [Ranking utilities](recommendation/utils.py)

### User-based collaborative filtering

The collaborative component builds a sparse matrix of user–campaign interactions. Its rows are normalized, and user similarity is computed from weighted interaction profiles. Related users' interactions contribute to candidate scores, excluding the current user's own row from neighborhood scoring.

Popularity is computed separately from qualifying view and donation events, using the same recency weighting.

**Implementation:** [Collaborative filtering](recommendation/collaborative_filtering.py)

### Hybrid scoring and diversity reranking

| Ranking signal | Weight |
| --- | ---: |
| Content-based cosine similarity | **45%** |
| User-based collaborative filtering | **35%** |
| Popularity | **20%** |

```text
hybrid_score = 0.45 × content_similarity
             + 0.35 × normalized_collaborative_score
             + 0.20 × normalized_popularity
```

Collaborative and popularity signals are normalized using their positive candidate maxima. The final score is then reranked with greedy Maximal Marginal Relevance:

```text
MMR(candidate) = 0.70 × normalized_relevance
               − 0.30 × maximum_similarity_to_selected_items
```

Candidates are selected one at a time until the requested Top-N list is complete. Unknown user profiles receive zero content/collaborative signals where applicable, leaving popularity as an available ranking signal. Empty candidate sets return an empty list.

The weights and thresholds are original engineering settings, not empirically optimized hyperparameters.

**Implementation:** [Hybrid ranking pipeline](recommendation/recommendation_router.py) · [MMR](recommendation/utils.py) · [Configuration](recommendation/schemas.py)

## 2. Multilingual neural translation

The NLP module uses **Helsinki-NLP OPUS-MT pretrained encoder-decoder models** through Hugging Face Transformers.

| Component | Implementation |
| --- | --- |
| Supported language codes | French (fr), English (en), Arabic (ar) |
| Device selection | CUDA, Apple MPS or CPU |
| Model loading | On-demand tokenizer/model loading with an LRU cache of 12 entries |
| Inference | PyTorch inference mode and model evaluation mode |
| Decoding | Beam search (4 beams), maximum 256 generated tokens |
| Repetition control | No-repeat 3-grams |

Language-pair checkpoints are selected using the source and target language codes. Actual translation depends on checkpoint availability; the repository does not claim that every direction has been tested or benchmarked.

**Implementation:** [Neural inference](translation/i18n_router.py)

### Localization and pretranslation

The localization module preserves the original multilingual workflow as an AI-only service:

1. Normalize the requested language code.
2. Reuse a nonempty target-language field when present.
3. Otherwise select an available source field and run neural translation.
4. Cache successful translations by text, source language and target language.
5. Optionally precompute title and description variants across FR/EN/AR.

The text cache is bounded to 2,048 entries and process-local. No personal donor information is required for the standalone example.

```python
from translation.localization import pretranslate_fields

campaign = {
    "title_fr": "Soutien scolaire",
    "description_fr": "Fournir des livres à des élèves."
}
localized = pretranslate_fields(campaign)
```

This example invokes real pretrained inference on fictional text; it does not return hard-coded translations.

**Implementation:** [Localization module](translation/localization.py) · [Runnable example](examples/pretranslate_campaign.py)

## 3. FastAPI — AI inference and integration

| Method | Endpoint | Function |
| --- | --- | --- |
| GET | `/reco/recommendations` | Personalized campaign ranking; supports user ID, Top-K, language and seen-item filtering |
| POST | `/reco/events` | Record an interaction for the ranking pipeline |
| POST | `/reco/reindex` | Refresh the content index and collaborative matrix |
| POST | `/i18n/translate` | Translate text with pretrained neural models |
| GET | `/i18n/healthz` | Report selected device and supported language codes |

The recommendation layer uses two MongoDB collections: `campaigns` and `events`. The minimal API deliberately does not include the original business application.

### Run locally

**Requirements:** Python 3.10+ (3.11 in CI), an authorized MongoDB instance, and access to model checkpoints for neural inference.

```bash
git clone https://github.com/MahdiBenHalima/DonAssos-AI.git
cd DonAssos-AI
python -m venv .venv
```

Activate the environment:

- **Windows PowerShell:** `.venv\Scripts\Activate.ps1`
- **Linux/macOS:** `source .venv/bin/activate`

```bash
python -m pip install -r requirements.txt
```

Configure your own authorized local database; the API requires the MongoDB URI when imported.

```bash
export MONGODB_URI="mongodb://localhost:27017"
export MONGODB_DB_NAME="donassos"
uvicorn app:app --reload
```

On PowerShell, use `$env:MONGODB_URI="mongodb://localhost:27017"` and `$env:MONGODB_DB_NAME="donassos"`.

Explore the API at **http://127.0.0.1:8000/docs**.

### Example: personalized recommendations

```bash
python -m examples.live_recommendations YOUR_EXISTING_USER_ID
```

This calls the actual API with an existing authorized user ID. It does not fabricate campaign records or predicted rankings.

### Example: neural translation

```bash
curl -X POST "http://127.0.0.1:8000/i18n/translate" \
  -H "Content-Type: application/json" \
  -d '{"text":"Bonjour","src_lang":"fr","tgt_lang":"en"}'
```

For a database-independent localization demonstration:

```bash
python -m examples.pretranslate_campaign
```

First-time translation requires model downloads, or locally cached compatible checkpoints.

## 4. Verification and engineering quality

| Validation area | What the tests check |
| --- | --- |
| Ranking utilities | MMR selection, sparse normalization and temporal decay |
| MongoDB integration | Real hybrid ranking, approved-only filtering, seen-item exclusion, event ingestion and reindexing |
| NLP orchestration | Existing language-field reuse, fallback translation, cache behavior and pretranslation |
| CI | Python 3.11 and isolated MongoDB service through GitHub Actions |

```bash
python -m pip install pytest-asyncio
python -m pytest -q
```

Use a disposable MongoDB server for integration tests. Those tests write fictional campaigns and events into a randomly named test database and remove it afterward. Localization tests mock model inference to validate orchestration without downloading checkpoints.

[View GitHub Actions](https://github.com/MahdiBenHalima/DonAssos-AI/actions)

**Validation scope:** software behavior and integration, not real-donor recommendation accuracy, translation quality or production-scale performance. This public release retains compatibility fixes for sparse operations, MongoDB timestamps, small TF-IDF collections and NumPy 2.

## 5. Project structure

```text
DonAssos-AI/
├── recommendation/
│   ├── collaborative_filtering.py
│   ├── content_similarity.py
│   ├── database.py
│   ├── recommendation_router.py
│   ├── schemas.py
│   ├── signals.py
│   └── utils.py
├── translation/
│   ├── i18n_router.py
│   └── localization.py
├── examples/
│   ├── live_recommendations.py
│   ├── pretranslate_campaign.py
│   └── translation_demo.py
├── tests/
│   ├── test_localization.py
│   ├── test_mongodb_integration.py
│   └── test_ranking.py
├── .github/workflows/ai-tests.yml
├── .env.example
├── app.py
├── requirements.txt
└── README.md
```

## 6. Technology stack

| Area | Technologies |
| --- | --- |
| Machine learning and ranking | Python, NumPy, SciPy, scikit-learn, TF-IDF, collaborative filtering, MMR |
| Neural NLP | PyTorch, Hugging Face Transformers, OPUS-MT, SentencePiece |
| Data access | MongoDB, Motor, PyMongo |
| AI API | FastAPI, Pydantic, Uvicorn |
| Validation and reproducibility | pytest, pytest-asyncio, GitHub Actions |
| Original application | Flutter, FastAPI and MongoDB (business application excluded from this release) |

## 7. Evaluation methodology and engineering limitations

| Evaluation dimension | Recommended measurement | Public evidence |
| --- | --- | --- |
| Ranking relevance | Recall@K, NDCG@K, MAP | Requires authorized historical interaction holdout |
| Diversity | Intra-list diversity and catalog coverage | MMR behavior verified in software tests |
| Cold start | New-user and new-item cohorts | No independent effectiveness benchmark |
| Translation quality | chrF, BLEU, human review by language direction | No measured quality score published |
| Runtime | Query/model latency and memory under load | No production benchmark published |

A stronger evaluation would compare the hybrid ranker against content-only, collaborative-only and popularity baselines using chronological splits. Translation quality should be independently assessed across available checkpoints and language directions.

The current recommender uses lexical representations, shared in-memory indexes and dense candidate conversion during MMR. Production-scale deployment would require concurrency control, profiling, stronger privacy controls and memory-aware retrieval.

## 8. Public release and technical boundaries

This repository presents the **AI engineering work from the original DonAssos internship project**. Original donor records, credentials, private database configuration, authentication, payment integrations and the Flutter application are not distributed.

The recommendation and translation code is real; synthetic fixtures are used only for software verification. The standalone API lacks the original business application's authorization layer and must not be exposed publicly without authentication, authorization, appropriate limits and privacy safeguards.

---

**Author:** [Mahdi Ben Halima](https://github.com/MahdiBenHalima) · ENET'Com — Telecommunications Engineering

**Context:** AI & Development Internship — IT-BAFA

**Focus:** Applied Machine Learning · Hybrid Recommendation Systems · Multilingual NLP · AI Integration · Reproducible Engineering
