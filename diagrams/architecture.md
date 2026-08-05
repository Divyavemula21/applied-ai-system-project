# System Architecture — Music Recommender Reliability Demo

This is the same diagram as [architecture.mmd](architecture.mmd), wrapped in a fenced
`mermaid` block so it renders directly on GitHub / in the VS Code Markdown preview.

The system is a **deterministic, rule-based scorer** — there is no LLM, retrieval model,
or vector store in the code. The role tags in `[brackets]` name the job each real
function performs, so the pipeline maps onto the usual AI-system roles
(retrieval → scoring → guardrail → evaluation → testing) without inventing components
that do not exist.

```mermaid
flowchart TD

    %% Music Recommender Reliability Demo - system architecture.
    %% Verified against src/main.py, src/recommender.py, tests/test_recommender.py.
    %% Render with https://mermaid.live or the VS Code Mermaid preview.
    %% This system is a deterministic, rule-based scorer: there is no LLM and no
    %% vector store, so the [bracketed] tags name the job each real function does.

    %% ============ 1. INPUT ============
    subgraph IN["1. INPUT"]
        CSV[("data/songs.csv<br/>17 songs x 15 fields")]
        PROF["USER_PROFILES<br/>4 taste profiles<br/>src/main.py"]
        MODE["SCORING_MODE + MODES<br/>Balanced / Genre-First /<br/>Mood-First / Energy-Focused<br/>[Strategy config]"]
    end

    %% ============ 2. PROCESS ============
    subgraph CORE["2. PROCESS - src/recommender.py"]
        LOAD["load_songs()<br/>[Retriever] CSV rows to typed dicts"]
        FUNC["recommend_songs()<br/>dict path, called by src/main.py"]
        OOP["Recommender.recommend()<br/>object path, exercised by tests"]
        GUARD{"validate_user_profile()<br/>[Guardrail]<br/>target energy must be 0.0-1.0"}
        ERR["raise RecommendationGuardrailError<br/>run stops, nothing is ranked"]
        SCORE["score_song() / _score_song()<br/>both call _score()<br/>[Scoring Agent] weighted rules: genre,<br/>mood, energy, acoustic, decade, tags,<br/>language, popularity, explicit penalty"]
        REASONS["reasons[] per song<br/>[Explainability trace]<br/>one line per point awarded"]
        SORT["sort by score, descending<br/>[Ranker]"]
        DIV["_diversified_order()<br/>[Fairness re-ranker] optional:<br/>repeat artist -1.5, repeat genre -0.75"]
        TOPK["final top-k:<br/>song + score + reasons"]
    end

    %% ============ 3. EVALUATE AND OUTPUT ============
    subgraph OUT["3. EVALUATE + OUTPUT - tables to stdout, trace to recommender.log"]
        CONF["calculate_confidence_score()<br/>[Evaluator] mean top-k score / 5.0,<br/>capped at 1.0"]
        SCORELINE["printed: Reliability confidence<br/>score 0.00-1.00"]
        TABLE["render_table() in src/main.py<br/>rank | title | artist | score | reasons"]
        CMP["compare_modes() / compare_diversity()<br/>side-by-side A/B blocks"]
        LOG["logging to recommender.log<br/>INFO: every guardrail pass<br/>ERROR: every rejection + its reason<br/>console shows WARNING and above only"]
    end

    %% ============ 4. CHECKING THE RESULTS ============
    subgraph CHECK["4. CHECKING THE RESULTS - testing + human judgement"]
        TEST["tests/test_recommender.py<br/>[Automated tester] 44 cases:<br/>ranking, explanations, guardrails,<br/>CSV parsing, scoring math, confidence<br/>44 passed"]
        REVIEW["HUMAN REVIEW<br/>read reasons[] and judge each rank<br/>against what that listener would want"]
        EVAL["src/evaluate.py<br/>[Reliability harness] those judgements<br/>re-run as 16 machine criteria<br/>-> markdown table + JSON<br/>15 pass, 1 fail"]
        BIAS["KNOWN FAIL = REAL LIMITATION<br/>energy spread 0.40 at target 0.5<br/>vs 0.62 at target 0.9, so a moderate<br/>listener's energy preference is ignored"]
        DOCS["evaluation.md - results tables<br/>model_card.md - bias + limitations<br/>ai_interactions.md - manual checks"]
        TUNE["HUMAN DECISION<br/>retune the weights, penalties or mode<br/>in src/recommender.py, then re-run<br/>[feedback loop back to 1. INPUT]"]
    end

    %% ---- input into the two request paths ----
    CSV --> LOAD
    LOAD --> FUNC
    PROF --> FUNC
    MODE --> FUNC
    MODE --> OOP

    %% ---- guardrail gate: BOTH paths go through it ----
    OOP --> GUARD
    FUNC --> GUARD
    GUARD -->|"invalid profile"| ERR
    GUARD -->|"valid profile"| SCORE
    ERR -.->|"logged at ERROR"| LOG

    %% ---- score, rank, re-rank ----
    SCORE --> REASONS
    SCORE --> SORT
    SORT -->|"diversity=False"| TOPK
    SORT -->|"diversity=True"| DIV
    DIV --> TOPK
    REASONS --> TOPK

    %% ---- evaluate then present ----
    TOPK --> CONF
    TOPK --> TABLE
    CONF --> SCORELINE
    TABLE --> CMP
    GUARD -.-> LOG

    %% ---- automated checking: which components the tests cover ----
    OOP -.->|"covered by tests"| TEST
    FUNC -.->|"covered by tests"| TEST
    GUARD -.->|"covered by tests"| TEST
    LOAD -.->|"covered by tests"| TEST
    DIV -.->|"covered by tests"| TEST
    CONF -.->|"covered by tests"| TEST

    %% ---- human checking, then encoded as re-runnable criteria ----
    TABLE --> REVIEW
    SCORELINE --> REVIEW
    REASONS -.->|"audit surface"| REVIEW
    REVIEW -->|"judgements written down as checks"| EVAL
    EVAL --> BIAS
    TEST --> DOCS
    EVAL --> DOCS
    BIAS --> DOCS
    DOCS --> TUNE

    %% ============ styling ============
    classDef input fill:#e8f0fe,stroke:#3b6ea5,stroke-width:1px,color:#10243e
    classDef process fill:#eef7ee,stroke:#4a7c4a,stroke-width:1px,color:#14301a
    classDef control fill:#fff4e5,stroke:#b3730c,stroke-width:1px,color:#3d2600
    classDef evaluate fill:#f3ecfb,stroke:#6b46a8,stroke-width:1px,color:#26123f
    classDef output fill:#f4f5f7,stroke:#6b7280,stroke-width:1px,color:#1f2328
    classDef human fill:#fdeaea,stroke:#b3413f,stroke-width:1px,color:#3d1211
    classDef alert fill:#ffe0e0,stroke:#c0392b,stroke-width:2px,color:#3d1211

    class CSV,PROF,MODE input
    class LOAD,FUNC,OOP,SCORE,REASONS,SORT,TOPK process
    class GUARD,ERR,DIV control
    class CONF evaluate
    class SCORELINE,TABLE,CMP,LOG output
    class TEST,REVIEW,DOCS,TUNE human
    class EVAL evaluate
    class BIAS alert
```

## Components

| Diagram node | Where it lives | Role it plays |
| --- | --- | --- |
| `data/songs.csv` | [../data/songs.csv](../data/songs.csv) | The catalog: 17 songs, 15 attributes each. |
| `USER_PROFILES` | [../src/main.py](../src/main.py) | Four hardcoded taste profiles (High-Energy Pop, Chill Lofi, Deep Intense Rock, Clean Nostalgic Synthwave). |
| `SCORING_MODE` / `MODES` | [../src/recommender.py](../src/recommender.py) | Strategy pattern: four interchangeable `ScoringMode` weight bundles. |
| `load_songs()` | `src/recommender.py` | **Retriever.** Reads the CSV and coerces each column to int / float / bool / list. |
| `recommend_songs()` | `src/recommender.py` | Functional dict entry point — the one `src/main.py` actually calls. |
| `Recommender.recommend()` | `src/recommender.py` | Object entry point over `Song` / `UserProfile` — the one the tests exercise. |
| `validate_user_profile()` / `validate_catalog()` | `src/recommender.py` | **Guardrails.** Raise `RecommendationGuardrailError` for a non-dict profile, energy outside 0.0–1.0, a non-string or blank genre/mood, an empty or malformed catalog, or a nonsense `k`. Called from **both** entry points. |
| `score_song()` / `_score_song()` → `_score()` | `src/recommender.py` | **Scoring agent.** One shared weighted-rule engine over genre, mood, energy, acousticness, decade, mood tags, language, popularity, plus an explicit-content penalty. Returns `(score, reasons)`. |
| `reasons[]` | `src/recommender.py` | **Explainability trace.** Every branch that changes the score appends a readable line, so the arithmetic behind a rank is auditable. |
| sort + `_diversified_order()` | `src/recommender.py` | **Ranker and fairness re-ranker.** Sorts descending, then optionally penalises repeat artists (−1.5) and repeat genres (−0.75) at rank time to break up monopolies. |
| `calculate_confidence_score()` | `src/recommender.py` | **Evaluator.** Mean of the top-k scores ÷ 5.0, capped at 1.0; printed per profile as the reliability confidence score. |
| `render_table()`, `compare_modes()`, `compare_diversity()` | `src/main.py` | **Presentation.** ASCII tables and A/B comparison blocks on stdout. |
| `tests/test_recommender.py` | [../tests/test_recommender.py](../tests/test_recommender.py) | **Automated tester.** 44 pytest cases across ranking, explanations, guardrails, CSV parsing, scoring math, and the confidence metric. |
| `src/evaluate.py` | [../src/evaluate.py](../src/evaluate.py) | **Reliability harness.** Re-runs 16 human-evaluation criteria as machine checks, printing a pass/fail table and writing `evaluation_results.json`. Exits non-zero while any criterion fails. |
| `recommender.log` | generated at run time | **Audit trail.** INFO for every guardrail pass, ERROR with the reason for every rejection. |

## How to read the flow

**Input → process → output** runs top to bottom. The CSV and a taste profile enter, a
request goes through one of the two entry points, the scoring agent produces a score
plus a `reasons[]` list for every song, the ranker (and optionally the fairness
re-ranker) picks the top-k, the evaluator scores the *reliability of that whole set*,
and the presentation layer prints it. The ranking tables go to stdout; the only file
written during a normal run is `recommender.log`, the guardrail audit trail.

**Where results get checked** is the bottom band, and it happens three ways:

1. **Automated** — the dashed `covered by tests` edges run from each component into
   `tests/test_recommender.py`, showing what the 44 pytest cases actually reach: both
   entry points, the guardrails, the CSV loader, the diversity re-ranker, and the
   evaluator.
2. **Human** — the printed table, the confidence line, and especially the `reasons[]`
   trace (the dashed `audit surface` edge) are what a person reads to judge whether a
   ranking makes sense for that listener.
3. **Human judgement, made re-runnable** — those judgements don't stay as prose. The
   `judgements written down as checks` edge feeds `src/evaluate.py`, which re-runs 16 of
   them as machine criteria and prints a pass/fail table. That closes the loop as a
   human decision to retune the weights, the diversity penalties, or the active scoring
   mode, then re-run.

## What the diagram records honestly

**A gap that was found and fixed.** An earlier version of this diagram drew the
guardrail as reachable from `Recommender.recommend()` but *not* from
`recommend_songs()` — the path `src/main.py` actually uses — so the CLI scored
unvalidated input. A failing test surfaced it. Both entry points now flow into the
`GUARD` node, and `test_object_path_uses_the_same_guardrail` pins both so it cannot
reopen quietly.

**A limitation that is still open.** The red `KNOWN FAIL` node is the energy bias: the
term `1 - |song energy - target energy|` spreads 0.62 across the catalog at target 0.9
but only 0.40 at target 0.5, so a moderate listener's energy preference is effectively
ignored. `python -m src.evaluate` reports it as a failing criterion and exits non-zero,
so it stays visible rather than becoming a paragraph that could be dropped. Details in
[../model_card.md](../model_card.md) section 6 and [../evaluation.md](../evaluation.md).

## Reproducing the run this diagram describes

```bash
python -m src.main       # ranks all four profiles, then mode + diversity comparisons
python -m pytest -q      # the automated checking layer -> 44 passed
python -m src.evaluate   # the reliability harness -> 15 of 16 criteria pass
```
