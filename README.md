# VibeMatch 2.0 — A Music Recommender That Shows Its Work

This is a command-line music recommender. It scores every song in a small catalog against a
listener's taste profile, ranks them, and prints the points behind each pick. Before it scores
anything it checks the input, and after it ranks it reports a confidence score for the list it
just produced.

Most recommenders hand you a list and expect you to trust it. This one shows its math. Every
song comes back with its own reasons — `genre match: pop (+2.0)`, `energy 0.82 close to target
0.9 (+0.92)` — so I can add the numbers up by hand and see exactly why a song won. There is no
machine learning model inside it, just weighted rules and sorting. That is the point: when the
scoring is fully visible, you can argue with it.

## The original project (Module 3)

My Module 3 project was **VibeMatch 1.0**, the Music Recommender Simulation. It took a short
taste profile — one favorite genre, one favorite mood, a target energy level, and whether the
listener likes acoustic music — and scored 17 songs from a CSV file against it, where a genre
match earned +2.0, a mood match +1.0, energy closeness up to +1.0, and acoustic agreement up to
+0.5. It sorted the songs highest first and printed a short reason list for each one. Because it
scored songs on their features rather than on play history, it could rank a brand-new song
perfectly well, but it was only ever a classroom simulation over a made-up catalog.

This project keeps that scoring core intact and builds a reliability layer around it: a guardrail
on the input, a confidence score wired into the main flow, five extra song attributes, four
scoring strategies I can switch between, a diversity penalty, and a pytest suite.

## Architecture overview

The diagram lives in [diagrams/architecture.mmd](diagrams/architecture.mmd), with a
[Markdown version](diagrams/architecture.md) that renders on GitHub and lists what each part
does. It reads top to bottom in four bands.

**1. Input.** `data/songs.csv` (17 songs, 15 attributes each), the four taste profiles in
[src/main.py](src/main.py), and whichever scoring mode I picked.

**2. Process.** All of it in [src/recommender.py](src/recommender.py). `load_songs()` reads the
CSV and converts each column to the right type. `validate_user_profile()` is the guardrail.
`score_song()` and `_score_song()` both call one shared `_score()` function, which returns a
score and a list of reasons. The songs then get sorted highest first, and
`_diversified_order()` can re-rank them to spread out repeated artists and genres.

**3. Evaluate and output.** `calculate_confidence_score()` rates the whole top-k list, and
`render_table()` prints the ranking with every reason on its own line. The tables go to the
terminal; the only file a normal run writes is `recommender.log`, which records every guardrail
pass and every rejection with its reason.

**4. Checking the results.** This is where the tests and I come in.
[tests/test_recommender.py](tests/test_recommender.py) holds 44 automated checks over ranking,
explanations, guardrails, CSV parsing, the scoring math, and the confidence metric.
[src/evaluate.py](src/evaluate.py) is the other half: it takes the judgements I made by reading
real output — "a lofi listener's top 3 should actually be calm" — and re-runs them as machine
checks, printing a pass/fail table. Results live in [evaluation.md](evaluation.md), with the
bias and limitations write-up in [model_card.md](model_card.md).

One thing in that diagram is easy to get wrong, so I drew it deliberately: the diversity penalty
can't live inside the per-song scoring function, because a song's penalty depends on which songs
were already picked — so it happens after sorting instead.

The diagram also used to record a real gap, where the guardrail was called from
`Recommender.recommend()` but not from `recommend_songs()` — the path the CLI actually uses. A
test caught it, and it is now fixed: both entry points validate, and
`test_object_path_uses_the_same_guardrail` pins both so it can't reopen quietly.

## Setup

Needs Python 3.9 or newer. Nothing downloads anything. Run these from the project root:

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the recommender
python -m src.main

# 4. Run the automated tests
python -m pytest -q

# 5. Run the reliability / human-evaluation harness
python -m src.evaluate
```

Run it from the project root, because it looks for `data/songs.csv` by a relative path. To change
the ranking strategy, edit `SCORING_MODE` at the top of [src/main.py](src/main.py) to
`"Balanced"`, `"Genre-First"`, `"Mood-First"`, or `"Energy-Focused"`.

Step 5 prints a pass/fail table and writes `evaluation_results.json`. It exits non-zero while any
criterion is failing, so it doubles as a check. Every run also appends to `recommender.log`.

## Sample interactions

These are all real output from `python -m src.main`, trimmed to fit.

### 1. A high-energy pop listener

**Input:** genre `pop`, mood `happy`, energy `0.9`, not acoustic, favorite decade `2020`, tags
`euphoric` and `energetic`, language `english`, prefers popular songs, explicit allowed.

**Output:**

```
===========================================
High-Energy Pop  (pop / happy / energy 0.9)
===========================================
Reliability confidence score: 1.00
+---+----------------+---------------+-------+------------------------------------------------+
| # | Title          | Artist        | Score | Reasons                                        |
+---+----------------+---------------+-------+------------------------------------------------+
| 1 | Sunrise City   | Neon Echo     |  6.75 | genre match: pop (+2.0)                        |
|   |                |               |       | mood match: happy (+1.0)                       |
|   |                |               |       | energy 0.82 close to target 0.9 (+0.92)        |
|   |                |               |       | produced/electronic, which you prefer (+0.41)  |
|   |                |               |       | from your favorite decade (2020s) (+1.0)       |
|   |                |               |       | tags match: euphoric (+0.5)                    |
|   |                |               |       | language match: english (+0.5)                 |
|   |                |               |       | popular (85/100) (+0.42)                       |
+---+----------------+---------------+-------+------------------------------------------------+
| 2 | Gym Hero       | Max Pulse     |  5.89 | genre match: pop (+2.0)                        |
|   |                |               |       | energy 0.93 close to target 0.9 (+0.97)        |
|   |                |               |       | produced/electronic, which you prefer (+0.47)  |
|   |                |               |       | from your favorite decade (2020s) (+1.0)       |
|   |                |               |       | tags match: energetic (+0.5)                   |
|   |                |               |       | language match: english (+0.5)                 |
|   |                |               |       | popular (88/100) (+0.44)                       |
+---+----------------+---------------+-------+------------------------------------------------+
```

Gym Hero sits at number 2 even though its mood is intense, not happy. It wins on the two
heaviest factors, genre and energy, and the reason list makes that obvious instead of leaving me
guessing.

### 2. The same listener under all four scoring modes

**Input:** one profile, re-ranked by each mode in the `MODES` registry.

**Output:**

```
MODE COMPARISON for 'High-Energy Pop'

-- Balanced --
  1. Sunrise City       (pop/happy)  6.75
  2. Gym Hero           (pop/intense)  5.89
  3. Festival Sky       (edm/happy)  4.93

-- Genre-First --
  1. Sunrise City       (pop/happy)  7.29
  2. Gym Hero           (pop/intense)  6.40
  3. Festival Sky       (edm/happy)  4.43

-- Mood-First --
  1. Sunrise City       (pop/happy)  7.75
  2. Festival Sky       (edm/happy)  6.93
  3. Rooftop Lights     (indie pop/happy)  5.53

-- Energy-Focused --
  1. Sunrise City       (pop/happy)  7.09
  2. Gym Hero           (pop/intense)  6.83
  3. Festival Sky       (edm/happy)  6.43
```

Mood-First pushes the intense-mood Gym Hero out of the top 3 entirely and pulls up Rooftop
Lights instead. Same code, same songs, different weights.

### 3. The diversity penalty

**Input:** the Chill Lofi profile (lofi, chill, energy 0.3, likes acoustic), run with the penalty
off and then on.

**Output:**

```
DIVERSITY COMPARISON for 'Chill Lofi'

-- diversity OFF --
  1. Library Rain       (Paper Lanterns, lofi)  7.10
  2. Midnight Coding    (LoRoom, lofi)  6.43
  3. Sleepy Static      (LoRoom, lofi)  5.56
  4. Focus Flow         (LoRoom, lofi)  5.50
  5. Spacewalk Thoughts (Orbit Bloom, ambient)  3.74

-- diversity ON --
  1. Library Rain       (Paper Lanterns, lofi)  7.10
  2. Midnight Coding    (LoRoom, lofi)  5.68
  3. Spacewalk Thoughts (Orbit Bloom, ambient)  3.74
  4. Coffee Shop Stories (Slow Stereo, jazz)  2.62
  5. Sleepy Static      (LoRoom, lofi)  2.56
```

With the penalty off, one artist (LoRoom) filled three of the top four slots. With it on, LoRoom
keeps one high slot and an ambient track and a jazz track move into the top 5.

### 4. Bad input hitting the guardrail

**Input:** a profile with `target_energy = 1.5`, which is outside the allowed 0.0 to 1.0 range.

**Output:**

```
RecommendationGuardrailError: Target energy '1.5' must be a float between 0.0 and 1.0.
```

Nothing gets scored or ranked. The run stops right there.

One more result worth showing: the Clean Nostalgic Synthwave profile comes back with a confidence
score of **0.65** instead of 1.00. That's correct — the catalog holds only one synthwave song, so
there isn't much for a niche listener to match on. The confidence score is doing its job.

## Design decisions

**The weights live in a data object, not in four copies of the code.** I wanted four ranking
modes, but all four differ only by their weights, not by the steps of the algorithm. So instead
of writing a class per mode, I put the weights in a small frozen `ScoringMode` dataclass and let
one shared `_score()` function read from whichever mode gets passed in. The trade-off is that a
mode can only change weights. If I ever wanted a mode that filtered explicit songs out entirely
instead of penalizing them, it wouldn't fit this design.

**The diversity penalty happens at rank time.** A song's penalty depends on which songs are
already in the list, so it can't be a per-song feature. `_diversified_order()` builds the top-k
greedily after sorting. The trade-off is that greedy picking isn't guaranteed to produce the best
possible list, and the two penalties (−1.5 for a repeated artist, −0.75 for a repeated genre) are
numbers I chose by hand and tuned by looking at the output.

**Explanations are part of the output, not a debug flag.** Every scoring rule appends a reason
string, and the table prints each reason on its own line. The trade-off is that the tables get
tall and the output roughly doubles in size. I decided being able to audit a score was worth more
than a compact list.

**Everything defaults to the old behavior.** All five new song attributes and all the new
preferences have defaults, `mode=None` falls back to the original weights, and `diversity` is off
unless I turn it on. A profile that ignores the new features scores exactly what it scored in
VibeMatch 1.0, which is why my older tests kept passing while I added things.

**Plain `csv` and a hand-built table instead of pandas and tabulate.** The project runs with no
real third-party dependency. The trade-off is that `render_table()` is about 40 lines of column
width math that a library would have done in one call. (`requirements.txt` still lists pandas and
streamlit from the starter template. Neither is imported and both could go.)

**Confidence is just the mean score divided by 5.0.** It's simple, it stays between 0 and 1, and
I can explain it in one sentence. The trade-off is that 5.0 is a ceiling I picked myself, so the
number really means "how strongly did these songs match" and not "how likely is the listener to
agree." It's a relative signal, not an accuracy figure.

## Testing summary

The system proves it works four ways: automated tests, a human-evaluation harness, a confidence
score on every list it produces, and a log of every guardrail decision. Full results, including
the complete pass/fail table, are in [evaluation.md](evaluation.md).

**44 of 44 automated tests pass** (`python -m pytest -q`). **15 of 16 human-evaluation criteria
pass** (`python -m src.evaluate`); the one failure is the energy-bias limitation, which the
harness now measures instead of just describing. Confidence averaged **0.90** across the four
profiles, from 1.00 for a pop listener down to 0.65 for a niche synthwave listener. Accuracy on
guardrails went from partial to complete after I added the missing validation call to
`recommend_songs()` — the suite was 3 of 4 before that fix.

### What worked

The automated suite covers six areas: ranking (descending order, `k` limits, determinism, mode
switching, the diversity re-ranker), explanations (every pick carries a reason, and each reason
states its own points), guardrails (20 cases), CSV parsing (real floats, ints, lists and bools —
not strings), the scoring math, and the confidence metric.

Pinning exact numbers rather than just ranges is what made the tests useful. The explicit penalty
is asserted to cost exactly −3.0; I first confirmed that by hand, running Basement Riff through
the Deep Intense Rock profile both ways — **6.91** with `allow_explicit=True`, **3.91** with
`False`. The confidence test asserts exactly 0.4 for a known input. A malformed CSV is asserted to
name the offending row *and* column.

The guardrails now refuse out-of-range energy, wrong types, a blank genre, an empty catalog, a
song missing required fields, a nonsense `k`, a missing CSV file, and an unparseable number — and
each rejection is logged at ERROR with its reason before it is raised.

### What didn't

**The middling-energy listener still gets an unfair ranking, and it's the one criterion that
fails.** The energy term `1 - |song energy - target energy|` spreads 0.62 across the catalog at
target 0.9 but only **0.40** at target 0.5. For a moderate listener the feature collapses toward
a constant and barely affects their results, so the system effectively listens to extreme tastes
and ignores moderate ones. `python -m src.evaluate` exits non-zero while that's true, so it can't
quietly vanish from the record. Fixing it properly means rebalancing the catalog in the 0.55–0.75
range and normalizing energy per catalog rather than using a raw difference. Full write-up in
[model_card.md](model_card.md), section 6.

**Accuracy is still unmeasured.** Everything here tests whether the system does what I designed
it to do. Nothing tests whether the recommendations are actually *good* — that needs real
listeners rating real lists, which a 17-song invented catalog can't support.

### What I learned

The failing test was the most valuable thing in the suite. `validate_user_profile()` was called
from `Recommender.recommend()` but not from `recommend_songs()` — the path `src/main.py` actually
uses — so the CLI scored unvalidated input while the object path was protected. Both entry points
*looked* like they validated. Reading the code would never have caught it; only a test that
exercised each path separately did. That's the real cost of two APIs over one engine, and it's
why `test_object_path_uses_the_same_guardrail` now pins both.

The bigger lesson is that **passing tests say nothing about fairness**. The energy bias produces
output that is valid, in range, and fully explained — no assertion I wrote would ever flag it.
Catching it took reading results and asking whether they were *fair*, not whether they were
*correct*. So I encoded that question as a measurable criterion with a threshold, which is the
only reason it now shows up as a red row instead of a paragraph I could quietly drop.

## Reflection

The math in this project is simple enough that anyone could follow it, and that's exactly what surprised me. The hard part was never the algorithm. It was deciding what a good recommendation even is, and then proving the system delivered it. How much should genre outweigh mood? Is one artist taking three of five slots a bug or a preference? What does a confidence score of 0.65 actually let me claim? Those are all judgment calls, and writing them down as real numbers in the code turned them into something I could argue about instead of something invisible.

Making the system explain itself changed how I worked, too. Because every score arrived with its reasons, I could check the math by hand and find things I would never have spotted by staring at the code — like the skipped guardrail and the energy bias. Debugging *behavior* turned out to be a completely different skill from debugging *syntax*, and a system that just printed a list would have given me nothing to work with.

My responsible-AI reflection, the system's limitations, and how I collaborated with AI tools are in [model_card.md](model_card.md), sections 6 and 9, with the per-feature notes in [ai_interactions.md](ai_interactions.md).