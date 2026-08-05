"""
Automated reliability checks for the music recommender.

Grouped by what they prove:
  1. Ranking behaves correctly
  2. Explanations are present and honest
  3. Guardrails reject bad input instead of scoring it
  4. Data loading produces real types
  5. The scoring math is what the README claims
  6. The confidence metric stays inside its bounds
"""

import pytest

from src.recommender import (
    Song,
    UserProfile,
    Recommender,
    RecommendationGuardrailError,
    recommend_songs,
    score_song,
    load_songs,
    validate_user_profile,
    validate_catalog,
    calculate_confidence_score,
    BALANCED,
    GENRE_FIRST,
    MOOD_FIRST,
    EXPLICIT_PENALTY,
)

CATALOG_PATH = "data/songs.csv"


def make_small_recommender() -> Recommender:
    songs = [
        Song(
            id=1,
            title="Test Pop Track",
            artist="Test Artist",
            genre="pop",
            mood="happy",
            energy=0.8,
            tempo_bpm=120,
            valence=0.9,
            danceability=0.8,
            acousticness=0.2,
        ),
        Song(
            id=2,
            title="Chill Lofi Loop",
            artist="Test Artist",
            genre="lofi",
            mood="chill",
            energy=0.4,
            tempo_bpm=80,
            valence=0.6,
            danceability=0.5,
            acousticness=0.9,
        ),
    ]
    return Recommender(songs)


def pop_profile() -> UserProfile:
    return UserProfile(
        favorite_genre="pop",
        favorite_mood="happy",
        target_energy=0.8,
        likes_acoustic=False,
    )


def pop_prefs() -> dict:
    return {"genre": "pop", "mood": "happy", "energy": 0.8, "likes_acoustic": False}


def one_song() -> list:
    return [{
        "genre": "pop", "mood": "happy", "energy": 0.8, "acousticness": 0.2,
        "artist": "Test Artist", "title": "Test Pop Track",
    }]


# --- 1. Ranking ------------------------------------------------------------

def test_recommend_returns_songs_sorted_by_score():
    rec = make_small_recommender()
    results = rec.recommend(pop_profile(), k=2)

    assert len(results) == 2
    # Starter expectation: the pop, happy, high energy song should score higher
    assert results[0].genre == "pop"
    assert results[0].mood == "happy"


def test_scores_come_back_in_descending_order():
    """The core ranking promise: no song outranks a higher-scoring song."""
    songs = load_songs(CATALOG_PATH)
    results = recommend_songs(pop_prefs(), songs, k=5)

    scores = [score for _song, score, _reasons in results]
    assert scores == sorted(scores, reverse=True)


def test_k_limits_the_number_of_results():
    songs = load_songs(CATALOG_PATH)
    assert len(recommend_songs(pop_prefs(), songs, k=3)) == 3
    # k larger than the catalog returns everything, not an error.
    assert len(recommend_songs(pop_prefs(), songs, k=99)) == len(songs)


def test_ranking_is_deterministic():
    """Same input must give the same output -- no hidden randomness."""
    songs = load_songs(CATALOG_PATH)
    first = [s["title"] for s, _sc, _r in recommend_songs(pop_prefs(), songs, k=5)]
    second = [s["title"] for s, _sc, _r in recommend_songs(pop_prefs(), songs, k=5)]
    assert first == second


def test_scoring_mode_changes_the_ranking():
    """Switching strategy must actually re-rank, not just relabel."""
    songs = load_songs(CATALOG_PATH)
    prefs = {"genre": "pop", "mood": "happy", "energy": 0.9, "likes_acoustic": False}

    genre_first = [s["title"] for s, _sc, _r in
                   recommend_songs(prefs, songs, k=3, mode=GENRE_FIRST)]
    mood_first = [s["title"] for s, _sc, _r in
                  recommend_songs(prefs, songs, k=3, mode=MOOD_FIRST)]

    assert genre_first != mood_first
    # Mood-First weights mood 3.0, so its top 3 should be all happy songs.
    top_moods = [s["mood"] for s, _sc, _r in
                 recommend_songs(prefs, songs, k=3, mode=MOOD_FIRST)]
    assert top_moods == ["happy", "happy", "happy"]


def test_diversity_reranker_reduces_artist_domination():
    """The fairness re-ranker must break up a single artist's monopoly."""
    songs = load_songs(CATALOG_PATH)
    prefs = {"genre": "lofi", "mood": "chill", "energy": 0.3, "likes_acoustic": True}

    def top_artist_count(diversity: bool) -> int:
        results = recommend_songs(prefs, songs, k=4, diversity=diversity)
        artists = [song["artist"] for song, _sc, _r in results]
        return max(artists.count(a) for a in set(artists))

    assert top_artist_count(diversity=True) < top_artist_count(diversity=False)


def test_diversity_penalty_is_recorded_in_the_reasons():
    """A penalised song must say so, so the score drop is never silent."""
    songs = load_songs(CATALOG_PATH)
    prefs = {"genre": "lofi", "mood": "chill", "energy": 0.3, "likes_acoustic": True}
    results = recommend_songs(prefs, songs, k=5, diversity=True)

    all_reasons = [r for _s, _sc, reasons in results for r in reasons]
    assert any("diversity penalty" in r for r in all_reasons)


# --- 2. Explanations -------------------------------------------------------

def test_explain_recommendation_returns_non_empty_string():
    rec = make_small_recommender()
    song = rec.songs[0]

    explanation = rec.explain_recommendation(pop_profile(), song)
    assert isinstance(explanation, str)
    assert explanation.strip() != ""


def test_every_recommendation_carries_at_least_one_reason():
    """No song may appear in the output without an explanation."""
    songs = load_songs(CATALOG_PATH)
    for _song, _score, reasons in recommend_songs(pop_prefs(), songs, k=5):
        assert reasons, "a recommended song came back with no reasons"


def test_reasons_state_the_points_they_contributed():
    """Reasons must be auditable: each one shows its own point value."""
    _score, reasons = score_song(pop_prefs(), one_song()[0])
    assert any("genre match: pop (+2.0)" == r for r in reasons)


# --- 3. Guardrails ---------------------------------------------------------

def test_recommend_songs_uses_guardrails_for_invalid_profile_data():
    user_prefs = {
        "genre": "pop",
        "mood": "happy",
        "energy": 1.5,
        "likes_acoustic": False,
    }

    with pytest.raises(RecommendationGuardrailError):
        recommend_songs(user_prefs, one_song(), k=1)


def test_object_path_uses_the_same_guardrail():
    """Both entry points must be guarded -- this is the bug that shipped once."""
    bad_user = UserProfile(
        favorite_genre="pop", favorite_mood="happy",
        target_energy=1.5, likes_acoustic=False,
    )
    with pytest.raises(RecommendationGuardrailError):
        make_small_recommender().recommend(bad_user, k=1)


@pytest.mark.parametrize("energy", [1.5, -0.2, "loud", True])
def test_guardrail_rejects_out_of_range_and_wrong_typed_energy(energy):
    with pytest.raises(RecommendationGuardrailError):
        validate_user_profile({"genre": "pop", "mood": "happy", "energy": energy})


@pytest.mark.parametrize("energy", [0.0, 0.5, 1.0, 1])
def test_guardrail_accepts_energy_on_the_boundaries(energy):
    validate_user_profile({"genre": "pop", "mood": "happy", "energy": energy})


def test_guardrail_rejects_a_non_dict_profile():
    with pytest.raises(RecommendationGuardrailError):
        validate_user_profile(["pop", "happy", 0.5])


@pytest.mark.parametrize("genre", [123, ["pop"], "   "])
def test_guardrail_rejects_a_bad_genre(genre):
    with pytest.raises(RecommendationGuardrailError):
        validate_user_profile({"genre": genre, "mood": "happy", "energy": 0.5})


def test_guardrail_rejects_an_empty_catalog():
    with pytest.raises(RecommendationGuardrailError):
        recommend_songs(pop_prefs(), [], k=5)


def test_guardrail_rejects_a_song_missing_required_fields():
    broken = [{"title": "No Features", "artist": "Nobody", "genre": "pop"}]
    with pytest.raises(RecommendationGuardrailError):
        validate_catalog(broken)


@pytest.mark.parametrize("k", [0, -1, 2.5])
def test_guardrail_rejects_a_nonsense_k(k):
    with pytest.raises(RecommendationGuardrailError):
        recommend_songs(pop_prefs(), one_song(), k=k)


def test_missing_catalog_file_raises_a_clear_guardrail_error():
    with pytest.raises(RecommendationGuardrailError) as excinfo:
        load_songs("data/does_not_exist.csv")
    assert "not found" in str(excinfo.value)


def test_unparseable_number_in_the_csv_names_the_row_and_column(tmp_path):
    """A bad value must be reported, never silently dropped."""
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text(
        "id,title,artist,genre,mood,energy,acousticness\n"
        "1,Good Song,A,pop,happy,0.8,0.2\n"
        "2,Bad Song,B,pop,happy,very-loud,0.2\n",
        encoding="utf-8",
    )
    with pytest.raises(RecommendationGuardrailError) as excinfo:
        load_songs(str(bad_csv))

    message = str(excinfo.value)
    assert "Row 3" in message and "energy" in message


# --- 4. Data loading -------------------------------------------------------

def test_load_songs_converts_columns_to_real_types():
    songs = load_songs(CATALOG_PATH)
    assert len(songs) == 17

    song = songs[0]
    assert isinstance(song["energy"], float)
    assert isinstance(song["popularity"], int)
    assert isinstance(song["mood_tags"], list)      # not the raw "a|b" string
    assert isinstance(song["explicit"], bool)       # not the string "False"


def test_load_songs_parses_explicit_flags_both_ways():
    songs = load_songs(CATALOG_PATH)
    by_title = {s["title"]: s for s in songs}
    assert by_title["Storm Runner"]["explicit"] is True
    assert by_title["Sunrise City"]["explicit"] is False


# --- 5. Scoring math -------------------------------------------------------

def test_genre_and_mood_matching_is_case_insensitive():
    upper = dict(one_song()[0], genre="POP", mood="HAPPY")
    lower_score, _r = score_song(pop_prefs(), one_song()[0])
    upper_score, _r2 = score_song(pop_prefs(), upper)
    assert lower_score == pytest.approx(upper_score)


def test_perfect_energy_match_earns_the_full_energy_weight():
    song = dict(one_song()[0], energy=0.8)
    _score, reasons = score_song(pop_prefs(), song)
    assert any("energy 0.8 close to target 0.8 (+1.00)" in r for r in reasons)


def test_explicit_penalty_costs_exactly_the_configured_points():
    explicit_song = dict(one_song()[0], explicit=True)
    allowed, _r = score_song(dict(pop_prefs(), allow_explicit=True), explicit_song)
    blocked, _r2 = score_song(dict(pop_prefs(), allow_explicit=False), explicit_song)
    assert allowed - blocked == pytest.approx(EXPLICIT_PENALTY)


def test_tag_bonus_is_capped_so_one_song_cannot_run_away():
    """MAX_MATCHED_TAGS=2, so a 3-tag overlap must still only pay for 2."""
    prefs = dict(pop_prefs(), preferred_tags=["a", "b", "c"])
    two_tags = dict(one_song()[0], mood_tags=["a", "b"])
    three_tags = dict(one_song()[0], mood_tags=["a", "b", "c"])
    assert score_song(prefs, two_tags)[0] == pytest.approx(score_song(prefs, three_tags)[0])


def test_genre_first_mode_weights_genre_more_heavily_than_balanced():
    balanced, _r = score_song(pop_prefs(), one_song()[0], mode=BALANCED)
    genre_first, _r2 = score_song(pop_prefs(), one_song()[0], mode=GENRE_FIRST)
    # Genre-First pays 3.0 for the genre match where Balanced pays 2.0.
    assert genre_first - balanced == pytest.approx(1.0 - 0.5 * 1.0)


def test_a_profile_matching_nothing_scores_below_a_perfect_match():
    songs = load_songs(CATALOG_PATH)
    matching = recommend_songs(pop_prefs(), songs, k=1)[0][1]
    mismatched = recommend_songs(
        {"genre": "polka", "mood": "furious", "energy": 0.8, "likes_acoustic": False},
        songs, k=1,
    )[0][1]
    assert mismatched < matching


# --- 6. Confidence metric --------------------------------------------------

def test_confidence_score_is_bounded_and_computable():
    recommendations = [
        ({"title": "Song A"}, 1.5, ["genre match"]),
        ({"title": "Song B"}, 2.5, ["mood match"]),
    ]

    confidence = calculate_confidence_score(recommendations)

    assert 0.0 <= confidence <= 1.0
    assert confidence == 0.4


def test_confidence_of_an_empty_result_is_zero():
    assert calculate_confidence_score([]) == 0.0


def test_confidence_never_exceeds_one_even_for_huge_scores():
    assert calculate_confidence_score([({"title": "X"}, 99.0, [])]) == 1.0


def test_confidence_stays_in_bounds_for_every_real_profile():
    songs = load_songs(CATALOG_PATH)
    profiles = [
        {"genre": "pop", "mood": "happy", "energy": 0.9, "likes_acoustic": False},
        {"genre": "lofi", "mood": "chill", "energy": 0.3, "likes_acoustic": True},
        {"genre": "rock", "mood": "intense", "energy": 0.85, "likes_acoustic": False},
        {"genre": "synthwave", "mood": "moody", "energy": 0.7, "likes_acoustic": False},
    ]
    for prefs in profiles:
        confidence = calculate_confidence_score(recommend_songs(prefs, songs, k=5))
        assert 0.0 <= confidence <= 1.0


def test_a_niche_listener_gets_lower_confidence_than_a_well_served_one():
    """The metric must actually detect a thin catalog, not just return 1.00."""
    songs = load_songs(CATALOG_PATH)
    well_served = calculate_confidence_score(recommend_songs(
        {"genre": "pop", "mood": "happy", "energy": 0.9, "likes_acoustic": False},
        songs, k=5))
    niche = calculate_confidence_score(recommend_songs(
        {"genre": "synthwave", "mood": "moody", "energy": 0.7, "likes_acoustic": False},
        songs, k=5))
    assert niche < well_served
