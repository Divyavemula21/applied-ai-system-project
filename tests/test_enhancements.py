"""
Automated checks for the four enhancements:

  1. Retrieval over the document corpus (src/knowledge.py)
  2. The agentic workflow (src/agent.py)
  3. Style specialization (src/personas.py)
  4. The evaluation harness itself (src/evaluate.py)

`tests/test_recommender.py` covers the underlying scoring engine.
"""

import json
import os

import pytest

from src.agent import (
    MAX_PER_ARTIST,
    MAX_STEPS,
    TOOLS,
    plan_goals,
    render_trace,
    run_agent,
    write_trace,
)
from src.knowledge import (
    TfidfIndex,
    adjacent_genres,
    compare_before_after,
    document_support,
    infer_profile,
    load_corpus,
    naive_profile_from_text,
    recommend_with_knowledge,
    tokenize,
)
from src.personas import (
    PERSONAS,
    baseline_explanation,
    evaluate_personas,
    fact_coverage,
    parse_reason,
    style_metrics,
    stylize,
    synthetic_profiles,
    vocabulary_overlap,
)
from src.recommender import RecommendationGuardrailError, load_songs, score_song

CATALOG_PATH = "data/songs.csv"


@pytest.fixture(scope="module")
def songs():
    return load_songs(CATALOG_PATH)


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


@pytest.fixture(scope="module")
def index(corpus):
    return TfidfIndex(corpus)


@pytest.fixture(scope="module")
def persona_report(songs):
    return evaluate_personas(songs)


# --- 1. Retrieval ------------------------------------------------------------

def test_corpus_loads_chunks_from_every_document(corpus):
    docs = {c.doc for c in corpus}
    assert docs == {"artist_profiles.md", "genre_guide.md", "song_reviews.md"}
    assert len(corpus) >= 30


def test_chunks_carry_parsed_metadata(corpus):
    reviews = [c for c in corpus if c.doc == "song_reviews.md"]
    assert len(reviews) == 17, "one review chunk per song"
    library_rain = next(c for c in reviews if c.section == "Library Rain")
    assert library_rain.meta["genre"] == "lofi"
    assert library_rain.meta["artist"] == "Paper Lanterns"
    assert "rain" in library_rain.text.lower()


def test_tokenize_drops_stopwords_and_single_characters():
    assert tokenize("Something CALM for the late-night a study") == [
        "something", "calm", "late", "night", "study"]


def test_missing_corpus_directory_is_a_guardrail_error():
    with pytest.raises(RecommendationGuardrailError) as excinfo:
        load_corpus("data/no_such_docs")
    assert "not found" in str(excinfo.value)


def test_search_ranks_the_obviously_relevant_chunk_first(index):
    hits = index.search("rain piano library quiet studying", k=3)
    assert hits, "expected at least one hit"
    assert hits[0][0].section == "Library Rain"
    assert 0.0 < hits[0][1] <= 1.0


def test_search_scores_are_sorted_descending(index):
    scores = [score for _chunk, score in index.search("gym workout energy", k=5)]
    assert scores == sorted(scores, reverse=True)


def test_search_of_unknown_words_returns_nothing(index):
    assert index.search("zzzz qqqq xyzzy", k=5) == []


@pytest.mark.parametrize("query", ["", "   ", None, 42])
def test_search_rejects_a_bad_query(index, query):
    with pytest.raises(RecommendationGuardrailError):
        index.search(query, k=3)


@pytest.mark.parametrize("k", [0, -1, 2.5])
def test_search_rejects_a_bad_k(index, k):
    with pytest.raises(RecommendationGuardrailError):
        index.search("calm study music", k=k)


def test_index_rejects_an_empty_chunk_list():
    with pytest.raises(RecommendationGuardrailError):
        TfidfIndex([])


def test_free_text_infers_a_low_energy_lofi_profile(index):
    profile = infer_profile("something calm for late-night studying", index)
    assert profile.prefs["genre"] == "lofi"
    assert profile.prefs["energy"] < 0.5
    assert profile.evidence, "inference must cite the chunks it used"
    assert profile.notes, "inference must explain itself"


def test_an_explicitly_named_genre_beats_the_retrieval_vote(index):
    profile = infer_profile("rainy afternoon jazz for cooking dinner", index)
    assert profile.prefs["genre"] == "jazz"
    assert any("named directly" in note for note in profile.notes)


def test_clean_audio_request_is_detected(index):
    assert infer_profile("gym music, keep it clean", index).prefs["allow_explicit"] is False
    assert infer_profile("gym music", index).prefs["allow_explicit"] is True


def test_inference_is_deterministic(index):
    first = infer_profile("upbeat music for a party", index).prefs
    second = infer_profile("upbeat music for a party", index).prefs
    assert first == second


def test_adjacent_genres_come_from_the_corpus(index):
    assert "ambient" in adjacent_genres(index.chunks, "lofi")
    assert "edm" in adjacent_genres(index.chunks, "synthwave")
    assert adjacent_genres(index.chunks, "not-a-genre") == []


def test_document_support_maps_chunks_back_to_songs(index):
    support = document_support(index, "rain piano library quiet")
    assert "library rain" in support
    score, chunk = support["library rain"]
    assert score > 0 and chunk.meta["title"] == "Library Rain"


def test_retrieval_augmented_ranking_cites_its_documents(songs, index):
    results, _profile = recommend_with_knowledge(
        "rainy afternoon jazz for cooking dinner", songs, index, k=3)
    assert len(results) == 3
    citations = [r for _s, _sc, reasons in results for r in reasons if "document match" in r]
    assert citations, "at least one pick should cite a supporting document"


def test_retrieval_beats_the_keyword_baseline_on_a_genreless_request(songs, index):
    report = compare_before_after("something calm for late-night studying", songs, index, k=5)
    assert report["after"]["confidence"] > report["before"]["confidence"]
    # The keyword scan cannot find a genre at all; retrieval can.
    assert report["before"]["profile"]["genre"] is None
    assert report["after"]["profile"]["genre"] == "lofi"


def test_naive_baseline_still_finds_a_literally_named_genre(songs):
    genres = sorted({s["genre"] for s in songs})
    moods = sorted({s["mood"] for s in songs})
    prefs = naive_profile_from_text("some jazz please", genres, moods)
    assert prefs["genre"] == "jazz"


def test_recommend_with_knowledge_rejects_an_empty_catalog(index):
    with pytest.raises(RecommendationGuardrailError):
        recommend_with_knowledge("calm study music", [], index, k=3)


# --- 2. Agentic workflow -----------------------------------------------------

def test_agent_terminates_and_returns_the_requested_number(songs, index):
    state = run_agent("upbeat gym music, nothing explicit", songs, index, k=5)
    assert state.finished
    assert len(state.candidates) == 5
    assert 0 < len(state.trace) <= MAX_STEPS


def test_agent_states_a_plan_before_acting():
    goals = plan_goals("some request", 5)
    assert len(goals) >= 4
    assert any("confidence" in g for g in goals)


def test_every_trace_step_is_fully_annotated(songs, index):
    state = run_agent("something calm for late-night studying", songs, index, k=5)
    for step in state.trace:
        assert step.tool in TOOLS
        assert step.thought.strip()
        assert step.result.strip()
        assert step.observation.strip()
    numbers = [s.number for s in state.trace]
    assert numbers == list(range(1, len(numbers) + 1))


def test_agent_widens_the_search_when_confidence_is_low(songs, index):
    state = run_agent("retro synthwave for a night drive", songs, index, k=5)
    tools = [s.tool for s in state.trace]
    assert "widen_genre" in tools
    # It must re-measure after widening rather than reporting the stale number.
    assert tools.count("check_confidence") >= 2


def test_agent_caps_one_artists_share_of_the_list(songs, index):
    state = run_agent("chill instrumental background music for deep work", songs, index, k=5)
    assert "cap_artist_share" in [s.tool for s in state.trace]
    artists = [song["artist"] for song, _sc, _r in state.candidates]
    assert max(artists.count(a) for a in set(artists)) <= MAX_PER_ARTIST


def test_agent_turns_the_explicit_penalty_into_a_hard_filter(songs, index):
    """The scorer only subtracts 3.0; a stated constraint has to actually hold."""
    state = run_agent("aggressive rock for lifting weights, keep it clean", songs, index, k=5)
    assert "enforce_clean_audio" in [s.tool for s in state.trace]
    assert not [s["title"] for s, _sc, _r in state.candidates if s.get("explicit")]


def test_widening_cannot_reintroduce_a_filtered_explicit_song(songs, index):
    """Regression: widen_genre used to re-score from scratch and undo the clean filter."""
    state = run_agent("aggressive rock for lifting weights, keep it clean", songs, index, k=5)
    tools = [s.tool for s in state.trace]
    if "widen_genre" in tools:
        assert tools.index("enforce_clean_audio") < tools.index("widen_genre")
    assert state.violations() == []


def test_each_remedial_tool_fires_at_most_once(songs, index):
    """This is what makes termination provable rather than hopeful."""
    for request in ("retro synthwave for a night drive",
                    "chill instrumental background music for deep work",
                    "aggressive rock for lifting weights, keep it clean"):
        tools = [s.tool for s in run_agent(request, songs, index, k=5).trace]
        for remedy in ("widen_genre", "cap_artist_share", "enforce_clean_audio"):
            assert tools.count(remedy) <= 1, f"{remedy} repeated for {request!r}"


def test_agent_is_deterministic(songs, index):
    a = run_agent("upbeat gym music", songs, index, k=5)
    b = run_agent("upbeat gym music", songs, index, k=5)
    assert [s.tool for s in a.trace] == [s.tool for s in b.trace]
    assert [s["title"] for s, _sc, _r in a.candidates] == \
           [s["title"] for s, _sc, _r in b.candidates]


@pytest.mark.parametrize("request_text", ["", "   ", None])
def test_agent_rejects_an_empty_request(songs, index, request_text):
    with pytest.raises(RecommendationGuardrailError):
        run_agent(request_text, songs, index, k=5)


def test_agent_rejects_a_nonsense_k(songs, index):
    with pytest.raises(RecommendationGuardrailError):
        run_agent("calm study music", songs, index, k=0)


def test_rendered_trace_contains_the_plan_and_every_step(songs, index):
    state = run_agent("upbeat gym music, nothing explicit", songs, index, k=5)
    text = render_trace(state)
    assert "### Plan (stated before any tool ran)" in text
    assert "### Reasoning trace" in text
    assert "### Final answer" in text
    for step in state.trace:
        assert f"`{step.tool}`" in text


def test_write_trace_creates_a_readable_file(songs, index, tmp_path):
    state = run_agent("calm study music", songs, index, k=3)
    path = write_trace(state, trace_dir=str(tmp_path))
    assert os.path.exists(path)
    assert "Reasoning trace" in open(path, encoding="utf-8").read()


# --- 3. Specialization -------------------------------------------------------

@pytest.mark.parametrize("reason,kind", [
    ("genre match: pop (+2.0)", "genre"),
    ("mood match: happy (+1.0)", "mood"),
    ("energy 0.82 close to target 0.9 (+0.92)", "energy"),
    ("from your favorite decade (2020s) (+1.0)", "decade"),
    ("tags match: euphoric (+0.5)", "tags"),
    ("language match: english (+0.5)", "language"),
    ("popular (85/100) (+0.42)", "popular"),
    ("explicit content, which you excluded (-3.0)", "explicit"),
    ("something the parser has never seen", "other"),
])
def test_reason_parser_recognises_every_reason_shape(reason, kind):
    assert parse_reason(reason).kind == kind


def test_reason_parser_extracts_values_and_points():
    fact = parse_reason("energy 0.82 close to target 0.9 (+0.92)")
    assert fact.value == "0.82" and fact.target == "0.9" and fact.points == "+0.92"


@pytest.mark.parametrize("name", sorted(PERSONAS))
def test_each_persona_differs_from_the_baseline(songs, name):
    prefs = {"genre": "pop", "mood": "happy", "energy": 0.9, "likes_acoustic": False}
    song = songs[0]
    _score, reasons = score_song(prefs, song)
    styled = stylize(reasons, song, name)
    base = baseline_explanation(reasons)
    assert styled != base
    assert vocabulary_overlap(base, styled) < 0.5


def test_unknown_persona_is_rejected(songs):
    with pytest.raises(KeyError):
        stylize(["genre match: pop (+2.0)"], songs[0], "shakespeare")


def test_baseline_passthrough_matches_the_recommender(songs):
    reasons = ["genre match: pop (+2.0)"]
    assert stylize(reasons, songs[0], "baseline") == baseline_explanation(reasons)


def test_styling_never_changes_the_score(songs, persona_report):
    assert persona_report["identity_checks"]["scores_identical_across_personas"] is True


def test_every_persona_is_distinguishable_from_every_other(persona_report):
    assert persona_report["identity_checks"]["every_persona_differs_from_every_other"] is True


def test_dj_voice_conforms_to_its_no_numbers_exemplars(persona_report):
    base = persona_report["personas"]["baseline"]["digits"]
    dj = persona_report["personas"]["radio_dj"]["digits"]
    assert dj < base * 0.25


def test_critic_voice_conforms_to_its_long_form_exemplars(persona_report):
    base = persona_report["personas"]["baseline"]["words"]
    critic = persona_report["personas"]["music_critic"]["words"]
    assert critic > base * 1.5


def test_librarian_voice_uses_short_clipped_sentences(persona_report):
    librarian = persona_report["personas"]["librarian"]
    baseline = persona_report["personas"]["baseline"]
    assert librarian["sentences"] > baseline["sentences"]
    assert librarian["avg_sentence_words"] < baseline["avg_sentence_words"]


def test_synthetic_dataset_is_deterministic_and_sized():
    first, second = synthetic_profiles(), synthetic_profiles()
    assert first == second
    assert len(first) == 45          # 5 genres x 3 moods x 3 energies
    assert all(0.0 <= p["energy"] <= 1.0 for p in first)


def test_vocabulary_overlap_bounds():
    assert vocabulary_overlap("same words here", "same words here") == 1.0
    assert vocabulary_overlap("alpha beta", "gamma delta") == 0.0


def test_fact_coverage_is_a_fraction():
    reasons = ["genre match: pop (+2.0)", "mood match: happy (+1.0)"]
    assert fact_coverage(reasons, "genre pop and mood happy") == 1.0
    assert 0.0 <= fact_coverage(reasons, "nothing relevant at all") <= 1.0


def test_style_metrics_do_not_split_sentences_on_decimals():
    """'0.82' must not read as two sentences."""
    assert style_metrics("Energy 0.82 against a target of 0.9.")["sentences"] == 1


# --- 4. The harness itself ---------------------------------------------------

def test_evaluation_harness_runs_and_reports_every_criterion():
    from src.evaluate import run

    report = run()
    summary = report["summary"]
    assert summary["total"] == summary["passed"] + summary["failed"]
    assert summary["total"] >= 30, "the harness should cover the enhancements too"
    assert report["corpus"]["chunks"] >= 30
    for row in report["results"]:
        assert row["result"] in {"Pass", "Fail"}
        assert row["evidence"].strip()


def test_harness_report_is_json_serialisable():
    from src.evaluate import run

    assert json.loads(json.dumps(run()))["summary"]["total"] >= 30
