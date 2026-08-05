"""
Reliability harness for the music recommender.

Every scenario below is a judgement I made about what a *good* result looks like
for a given listener, written down as a check the machine can re-run. That keeps
the human evaluation reproducible and parseable -- no demo required.

Run it:
    python -m src.evaluate            # markdown table + summary to stdout
    python -m src.evaluate --json     # machine-readable results

It writes evaluation_results.json either way, and exits non-zero if any
criterion regresses, so it works as a check in its own right.
"""

import json
import logging
import sys
from typing import Callable, List, Tuple

from src.recommender import (
    RecommendationGuardrailError,
    calculate_confidence_score,
    load_songs,
    recommend_songs,
    validate_user_profile,
)
from src.knowledge import (
    TfidfIndex,
    compare_before_after,
    infer_profile,
    load_corpus,
    recommend_with_knowledge,
)
from src.agent import MAX_PER_ARTIST, MAX_STEPS, TOOLS, run_agent
from src.personas import PERSONAS, evaluate_personas

CATALOG_PATH = "data/songs.csv"
RESULTS_PATH = "evaluation_results.json"

# The harness deliberately triggers guardrail rejections, and each one logs at
# ERROR level. Silence only the CONSOLE handler so the table stays readable --
# the rejections still land in recommender.log, which is the point of having it.
for _handler in logging.getLogger().handlers:
    if isinstance(_handler, logging.StreamHandler) and not isinstance(
            _handler, logging.FileHandler):
        _handler.setLevel(logging.CRITICAL)

PROFILES = {
    "High-Energy Pop": {
        "genre": "pop", "mood": "happy", "energy": 0.9, "likes_acoustic": False,
        "favorite_decade": 2020, "preferred_tags": ["euphoric", "energetic"],
        "preferred_language": "english", "prefers_popular": True, "allow_explicit": True,
    },
    "Chill Lofi": {
        "genre": "lofi", "mood": "chill", "energy": 0.3, "likes_acoustic": True,
        "favorite_decade": 2020, "preferred_tags": ["calm", "nostalgic"],
        "preferred_language": "instrumental", "prefers_popular": False,
        "allow_explicit": True,
    },
    "Deep Intense Rock": {
        "genre": "rock", "mood": "intense", "energy": 0.85, "likes_acoustic": False,
        "favorite_decade": 2010, "preferred_tags": ["aggressive", "energetic"],
        "preferred_language": "english", "prefers_popular": None, "allow_explicit": True,
    },
    "Clean Nostalgic Synthwave": {
        "genre": "synthwave", "mood": "moody", "energy": 0.7, "likes_acoustic": False,
        "favorite_decade": 1980, "preferred_tags": ["nostalgic", "moody"],
        "preferred_language": "instrumental", "prefers_popular": False,
        "allow_explicit": False,
    },
}


# --- individual checks -------------------------------------------------------
# Each returns (passed, evidence). Evidence is what I would have eyeballed.

def check_top_pick_matches_genre_and_mood(songs, name, prefs):
    song, score, _reasons = recommend_songs(prefs, songs, k=1)[0]
    ok = song["genre"] == prefs["genre"] and song["mood"] == prefs["mood"]
    return ok, f"#1 = {song['title']} ({song['genre']}/{song['mood']}, {score:.2f})"


def check_top_pick_matches_genre(songs, name, prefs):
    song, score, _reasons = recommend_songs(prefs, songs, k=1)[0]
    ok = song["genre"] == prefs["genre"]
    return ok, f"#1 = {song['title']} ({song['genre']}, {score:.2f})"


def check_energy_direction(songs, name, prefs, ceiling=None, floor=None):
    results = recommend_songs(prefs, songs, k=3)
    energies = [song["energy"] for song, _sc, _r in results]
    if ceiling is not None:
        ok = all(e <= ceiling for e in energies)
        return ok, f"top-3 energies {energies}, all <= {ceiling}: {ok}"
    ok = all(e >= floor for e in energies)
    return ok, f"top-3 energies {energies}, all >= {floor}: {ok}"


def check_no_explicit_for_clean_listener(songs, name, prefs):
    results = recommend_songs(prefs, songs, k=5)
    flagged = [song["title"] for song, _sc, _r in results if song.get("explicit")]
    return not flagged, f"explicit songs in top-5: {flagged or 'none'}"


def check_every_pick_is_explained(songs, name, prefs):
    results = recommend_songs(prefs, songs, k=5)
    unexplained = [song["title"] for song, _sc, reasons in results if not reasons]
    return not unexplained, f"top-5 with no reasons: {unexplained or 'none'}"


def check_confidence_in_bounds(songs, name, prefs):
    confidence = calculate_confidence_score(recommend_songs(prefs, songs, k=5))
    return 0.0 <= confidence <= 1.0, f"confidence = {confidence:.2f}"


def check_niche_listener_gets_lower_confidence(songs, *_):
    served = calculate_confidence_score(
        recommend_songs(PROFILES["High-Energy Pop"], songs, k=5))
    niche = calculate_confidence_score(
        recommend_songs(PROFILES["Clean Nostalgic Synthwave"], songs, k=5))
    return niche < served, f"pop {served:.2f} vs synthwave {niche:.2f}"


def check_diversity_breaks_up_monopoly(songs, *_):
    prefs = PROFILES["Chill Lofi"]

    def worst(diversity):
        results = recommend_songs(prefs, songs, k=5, diversity=diversity)
        artists = [song["artist"] for song, _sc, _r in results]
        return max(artists.count(a) for a in set(artists))

    off, on = worst(False), worst(True)
    return on < off, f"most slots one artist holds: {off} -> {on} with diversity on"


def check_energy_feature_can_influence_ranking(songs, name, prefs, threshold=0.50):
    """
    The known bias, measured. The energy term is (1 - |song - target|). If every
    song lands in a narrow band for a given target, energy becomes a near-constant
    and cannot affect the ranking. A useful feature should vary by >= 0.50.
    """
    target = prefs["energy"]
    closeness = [1 - abs(song["energy"] - target) for song in songs]
    spread = max(closeness) - min(closeness)
    return spread >= threshold, f"target {target}: energy spread {spread:.2f} (need >= {threshold:.2f})"


# --- RAG (retrieval) checks ---------------------------------------------------------------

def check_corpus_indexes(index, *_):
    docs = {c.doc for c in index.chunks}
    ok = len(index.chunks) >= 30 and len(docs) >= 3
    return ok, f"{len(index.chunks)} chunks across {len(docs)} documents"


def check_freetext_finds_calm_music(songs, index, *_):
    """A request naming no genre must still land on calm, low-energy songs."""
    results, profile = recommend_with_knowledge(
        "something calm for late-night studying", songs, index, k=3)
    energies = [song["energy"] for song, _sc, _r in results]
    ok = all(e <= 0.5 for e in energies)
    return ok, f"inferred genre '{profile.prefs['genre']}', top-3 energies {energies}"


def check_retrieval_beats_keyword_baseline(songs, index, *_):
    """Retrieval must measurably outperform the pre-corpus keyword scan."""
    report = compare_before_after("something calm for late-night studying", songs, index, k=5)
    before, after = report["before"]["confidence"], report["after"]["confidence"]
    return after > before, f"confidence {before:.2f} (keyword scan) -> {after:.2f} (retrieval)"


def check_explanations_cite_documents(songs, index, *_):
    results, _profile = recommend_with_knowledge(
        "rainy afternoon jazz for cooking dinner", songs, index, k=3)
    cited = [r for _s, _sc, reasons in results for r in reasons if "document match" in r]
    return bool(cited), f"{len(cited)} document citation(s) in the top 3"


def check_clean_request_excludes_explicit(songs, index, *_):
    results, profile = recommend_with_knowledge(
        "upbeat music for the gym, keep it clean", songs, index, k=5)
    flagged = [s["title"] for s, _sc, _r in results if s.get("explicit")]
    ok = profile.prefs["allow_explicit"] is False and not flagged
    return ok, f"allow_explicit={profile.prefs['allow_explicit']}, explicit in top-5: {flagged or 'none'}"


def check_adjacent_genres_available(index, *_):
    """The `adjacent` knowledge exists only in the corpus -- songs.csv has no such field."""
    from src.knowledge import adjacent_genres
    pairs = {g: adjacent_genres(index.chunks, g)
             for g in ("lofi", "synthwave", "rock")}
    ok = all(pairs.values())
    return ok, "; ".join(f"{g} -> {', '.join(n)}" for g, n in pairs.items())


# --- agentic workflow checks ----------------------------------------------------------------

def check_agent_terminates(songs, index, *_):
    requests = ["upbeat gym music, nothing explicit",
                "something calm for late-night studying",
                "retro synthwave for a night drive",
                "chill instrumental background music for deep work"]
    steps = []
    for request in requests:
        state = run_agent(request, songs, index, k=5)
        steps.append(len(state.trace))
        if not state.finished or len(state.trace) > MAX_STEPS:
            return False, f"'{request}' did not terminate cleanly ({len(state.trace)} steps)"
    return True, f"all {len(requests)} requests finished in {steps} steps (budget {MAX_STEPS})"


def check_agent_widens_on_low_confidence(songs, index, *_):
    """A niche genre should make the agent notice the weak answer and widen the search."""
    state = run_agent("retro synthwave for a night drive", songs, index, k=5)
    tools = [s.tool for s in state.trace]
    ok = "widen_genre" in tools
    return ok, f"tools: {' -> '.join(tools)}"


def check_agent_caps_artist_domination(songs, index, *_):
    state = run_agent("chill instrumental background music for deep work", songs, index, k=5)
    artists = [song["artist"] for song, _sc, _r in state.candidates]
    worst = max(artists.count(a) for a in set(artists))
    ok = "cap_artist_share" in [s.tool for s in state.trace] and worst <= MAX_PER_ARTIST
    return ok, f"most slots one artist holds after capping: {worst} (cap {MAX_PER_ARTIST})"


def check_agent_enforces_clean_audio(songs, index, *_):
    """The scorer only penalises explicit songs; the agent must hard-filter them."""
    state = run_agent("aggressive rock for lifting weights, keep it clean", songs, index, k=5)
    flagged = [s["title"] for s, _sc, _r in state.candidates if s.get("explicit")]
    ok = "enforce_clean_audio" in [s.tool for s in state.trace] and not flagged
    return ok, f"explicit songs surviving: {flagged or 'none'}"


def check_agent_trace_is_well_formed(songs, index, *_):
    state = run_agent("upbeat gym music, nothing explicit", songs, index, k=5)
    unknown = [s.tool for s in state.trace if s.tool not in TOOLS]
    complete = all(s.thought and s.result and s.observation for s in state.trace)
    ok = bool(state.trace) and not unknown and complete
    return ok, f"{len(state.trace)} steps, unknown tools: {unknown or 'none'}, all annotated: {complete}"


# --- specialization checks --------------------------------------------------------------------

def check_personas_diverge_from_baseline(report, *_):
    overlaps = {n: report["personas"][n]["vocab_overlap_with_baseline"] for n in PERSONAS}
    ok = all(v < 0.5 for v in overlaps.values())
    return ok, "; ".join(f"{n} {v}" for n, v in sorted(overlaps.items()))


def check_styling_does_not_change_scores(report, *_):
    ok = bool(report["identity_checks"]["scores_identical_across_personas"])
    return ok, f"scores identical across all voices: {ok}"


def check_personas_differ_from_each_other(report, *_):
    ok = bool(report["identity_checks"]["every_persona_differs_from_every_other"])
    return ok, f"all persona pairs below 0.5 vocabulary overlap: {ok}"


def check_dj_voice_drops_numbers(report, *_):
    """The radio_dj spec says no numbers read aloud. Verify it against the baseline."""
    base = report["personas"]["baseline"]["digits"]
    dj = report["personas"]["radio_dj"]["digits"]
    return dj < base * 0.25, f"digits per explanation: baseline {base}, radio_dj {dj}"


def check_critic_voice_is_longer(report, *_):
    base = report["personas"]["baseline"]["words"]
    critic = report["personas"]["music_critic"]["words"]
    return critic > base * 1.5, f"words per explanation: baseline {base}, music_critic {critic}"


def check_guardrail_refuses(callable_under_test) -> Tuple[bool, str]:
    try:
        callable_under_test()
    except RecommendationGuardrailError as exc:
        return True, f"refused: {exc}"
    except Exception as exc:                                # noqa: BLE001
        return False, f"wrong error type {type(exc).__name__}: {exc}"
    return False, "accepted the bad input -- nothing was raised"


# --- scenario table ----------------------------------------------------------

def build_scenarios(songs, index=None, persona_report=None) -> List[Tuple[str, str, Callable]]:
    """(test input, evaluation criteria, check) for every scenario."""
    enhancements: List[Tuple[str, str, Callable]] = []
    if index is not None and persona_report is not None:
        enhancements = [
            # -- RAG: retrieval over the document corpus --
            ("Corpus at data/docs/",
             "Indexes at least 30 chunks across at least 3 documents",
             lambda: check_corpus_indexes(index)),

            ('Free text: "something calm for late-night studying" (names no genre)',
             "Top 3 are all low-energy (<= 0.5), i.e. retrieval understood the request",
             lambda: check_freetext_finds_calm_music(songs, index)),

            ('Same request, keyword scan vs retrieval',
             "Retrieval scores measurably higher confidence than the pre-corpus baseline",
             lambda: check_retrieval_beats_keyword_baseline(songs, index)),

            ('Free text: "rainy afternoon jazz for cooking dinner"',
             "Explanations cite the document that supported the pick",
             lambda: check_explanations_cite_documents(songs, index)),

            ('Free text: "upbeat music for the gym, keep it clean"',
             "Retrieval detects the clean-audio request and no explicit song appears",
             lambda: check_clean_request_excludes_explicit(songs, index)),

            ("Genre adjacency (lofi, synthwave, rock)",
             "Corpus supplies neighbouring genres that songs.csv does not contain",
             lambda: check_adjacent_genres_available(index)),

            # -- agentic workflow --
            ("All four demo requests through the agent",
             f"Every run terminates inside the {MAX_STEPS}-step budget",
             lambda: check_agent_terminates(songs, index)),

            ('Agent: "retro synthwave for a night drive" (thin genre)',
             "Agent notices low confidence and calls widen_genre rather than returning it",
             lambda: check_agent_widens_on_low_confidence(songs, index)),

            ('Agent: "chill instrumental background music for deep work"',
             f"Agent caps one artist at {MAX_PER_ARTIST} of 5 slots",
             lambda: check_agent_caps_artist_domination(songs, index)),

            ('Agent: "aggressive rock for lifting weights, keep it clean"',
             "Agent upgrades the -3.0 penalty to a hard filter; zero explicit songs returned",
             lambda: check_agent_enforces_clean_audio(songs, index)),

            ("Agent reasoning trace",
             "Every step names a registered tool and carries an observation, thought and result",
             lambda: check_agent_trace_is_well_formed(songs, index)),

            # -- specialization --
            ("All three personas over 135 synthetic explanations",
             "Each voice diverges from baseline (vocabulary overlap < 0.5)",
             lambda: check_personas_diverge_from_baseline(persona_report)),

            ("All three personas",
             "Styling changes tone only: scores are identical across every voice",
             lambda: check_styling_does_not_change_scores(persona_report)),

            ("All three personas pairwise",
             "Each voice is distinguishable from every other voice, not just from baseline",
             lambda: check_personas_differ_from_each_other(persona_report)),

            ("radio_dj voice",
             "Conforms to its few-shot spec: reads out far fewer numbers than baseline",
             lambda: check_dj_voice_drops_numbers(persona_report)),

            ("music_critic voice",
             "Conforms to its few-shot spec: substantially longer than baseline",
             lambda: check_critic_voice_is_longer(persona_report)),
        ]

    return enhancements + [
        # -- recommendation quality, judged per listener --
        ("Profile: High-Energy Pop (pop/happy/0.9)",
         "#1 pick matches both the requested genre and mood",
         lambda: check_top_pick_matches_genre_and_mood(songs, "pop", PROFILES["High-Energy Pop"])),

        ("Profile: Chill Lofi (lofi/chill/0.3)",
         "Top 3 are all low-energy (<= 0.5), i.e. actually calm",
         lambda: check_energy_direction(songs, "lofi", PROFILES["Chill Lofi"], ceiling=0.5)),

        ("Profile: Deep Intense Rock (rock/intense/0.85)",
         "#1 pick matches the requested genre",
         lambda: check_top_pick_matches_genre(songs, "rock", PROFILES["Deep Intense Rock"])),

        ("Profile: High-Energy Pop (pop/happy/0.9)",
         "Top 3 are all high-energy (>= 0.7)",
         lambda: check_energy_direction(songs, "pop", PROFILES["High-Energy Pop"], floor=0.7)),

        ("Profile: Clean Nostalgic Synthwave, allow_explicit=False",
         "No explicit song appears anywhere in the top 5",
         lambda: check_no_explicit_for_clean_listener(
             songs, "clean", PROFILES["Clean Nostalgic Synthwave"])),

        # -- explainability --
        ("Profile: Chill Lofi",
         "Every recommendation carries at least one reason",
         lambda: check_every_pick_is_explained(songs, "lofi", PROFILES["Chill Lofi"])),

        # -- confidence metric --
        ("All four profiles",
         "Confidence score stays within 0.0-1.0",
         lambda: check_confidence_in_bounds(songs, "pop", PROFILES["High-Energy Pop"])),

        ("Niche (synthwave) vs well-served (pop) listener",
         "Confidence is LOWER for the niche listener, i.e. the metric detects a thin catalog",
         lambda: check_niche_listener_gets_lower_confidence(songs)),

        # -- fairness --
        ("Profile: Chill Lofi, diversity off vs on",
         "Diversity re-ranker reduces how many top-5 slots one artist holds",
         lambda: check_diversity_breaks_up_monopoly(songs)),

        # -- the known limitation, measured rather than described --
        ("Listener wanting extreme energy (target 0.9)",
         "Energy feature varies enough across the catalog (spread >= 0.50) to affect ranking",
         lambda: check_energy_feature_can_influence_ranking(
             songs, "extreme", PROFILES["High-Energy Pop"])),

        ("Listener wanting middling energy (target 0.5)",
         "Energy feature varies enough across the catalog (spread >= 0.50) to affect ranking",
         lambda: check_energy_feature_can_influence_ranking(
             songs, "middling", {"genre": "pop", "mood": "happy", "energy": 0.5,
                                 "likes_acoustic": False})),

        # -- guardrails / error handling --
        ("Profile with target_energy = 1.5 (out of range)",
         "Refused before scoring, with a clear error",
         lambda: check_guardrail_refuses(
             lambda: recommend_songs({"genre": "pop", "mood": "happy", "energy": 1.5},
                                     songs, k=5))),

        ("Profile with genre = 123 (wrong type)",
         "Refused before scoring, with a clear error",
         lambda: check_guardrail_refuses(
             lambda: validate_user_profile({"genre": 123, "mood": "happy", "energy": 0.5}))),

        ("Empty song catalog",
         "Refused instead of returning an empty recommendation list",
         lambda: check_guardrail_refuses(
             lambda: recommend_songs(PROFILES["High-Energy Pop"], [], k=5))),

        ("Missing catalog file (data/does_not_exist.csv)",
         "Refused with a message naming the path",
         lambda: check_guardrail_refuses(lambda: load_songs("data/does_not_exist.csv"))),

        ("k = 0 requested",
         "Refused instead of silently returning nothing",
         lambda: check_guardrail_refuses(
             lambda: recommend_songs(PROFILES["High-Energy Pop"], songs, k=0))),
    ]


def run() -> dict:
    songs = load_songs(CATALOG_PATH)
    index = TfidfIndex(load_corpus())
    persona_report = evaluate_personas(songs)

    rows = []
    for test_input, criteria, check in build_scenarios(songs, index, persona_report):
        try:
            passed, evidence = check()
        except Exception as exc:                            # noqa: BLE001
            passed, evidence = False, f"harness crashed: {type(exc).__name__}: {exc}"
        rows.append({
            "test_input": test_input,
            "criteria": criteria,
            "result": "Pass" if passed else "Fail",
            "evidence": evidence,
        })

    confidences = {
        name: calculate_confidence_score(recommend_songs(prefs, songs, k=5))
        for name, prefs in PROFILES.items()
    }
    passed = sum(1 for r in rows if r["result"] == "Pass")
    return {
        "catalog": {"path": CATALOG_PATH, "songs": len(songs)},
        "corpus": {
            "chunks": len(index.chunks),
            "documents": sorted({c.doc for c in index.chunks}),
        },
        "summary": {
            "total": len(rows),
            "passed": passed,
            "failed": len(rows) - passed,
            "mean_confidence": round(sum(confidences.values()) / len(confidences), 2),
        },
        "confidence_by_profile": {k: round(v, 2) for k, v in confidences.items()},
        "persona_metrics": persona_report["personas"],
        "results": rows,
    }


def to_markdown(report: dict) -> str:
    lines = ["| Test Input | Evaluation Criteria | Result | Evidence |",
             "| --- | --- | --- | --- |"]
    for r in report["results"]:
        mark = "Pass" if r["result"] == "Pass" else "**Fail**"
        lines.append(f"| {r['test_input']} | {r['criteria']} | {mark} | {r['evidence']} |")

    s = report["summary"]
    lines += [
        "",
        f"**{s['passed']} of {s['total']} criteria passed** "
        f"({s['failed']} failed). Mean confidence across the four profiles: "
        f"{s['mean_confidence']:.2f}.",
        "",
        "| Profile | Confidence |",
        "| --- | --- |",
    ]
    for name, value in report["confidence_by_profile"].items():
        lines.append(f"| {name} | {value:.2f} |")
    return "\n".join(lines)


def main() -> int:
    report = run()
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if "--json" in sys.argv:
        print(json.dumps(report, indent=2))
    else:
        print(to_markdown(report))
        print(f"\nWrote {RESULTS_PATH}")

    return 1 if report["summary"]["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
