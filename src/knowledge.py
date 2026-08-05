"""
Retrieval layer (the "RAG" enhancement).

The baseline recommender reads exactly one data source -- `data/songs.csv` -- and can only be
driven by a structured profile the user fills in by hand (genre, mood, energy, likes_acoustic).
This module adds a second source: a corpus of prose documents in `data/docs/`, chunked, indexed
with TF-IDF, and searched by cosine similarity.

Two things that buys us:

1. **Free-text requests.** "something calm for late-night studying" names no genre, no mood and
   no energy value, so the baseline cannot act on it. Retrieval maps the sentence onto documents,
   and the documents carry the structured metadata (`genre`, `typical_energy`, `typical_moods`)
   needed to build a real profile. See `infer_profile()`.
2. **Document-grounded explanations.** A recommendation can now cite the sentence that justified
   it, instead of only citing its own arithmetic. See `recommend_with_knowledge()`.

There is no neural model and no vector database here. TF-IDF with cosine similarity is classical
information retrieval -- chosen so the whole thing stays dependency-free, deterministic, and
auditable by hand, which is the same reason the scorer is rule-based.

Run it directly to see a before/after comparison:

    python -m src.knowledge "something calm for late-night studying"
"""

import logging
import math
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from src.recommender import (
    RecommendationGuardrailError,
    _reject,
    calculate_confidence_score,
    load_songs,
    score_song,
    validate_catalog,
)

DOCS_DIR = os.path.join("data", "docs")

# How many points a perfect document match can add to a song's score. Deliberately
# smaller than GENRE_WEIGHT (2.0): retrieval is evidence, not the whole argument.
KNOWLEDGE_WEIGHT = 1.5

# Words carrying no retrieval signal. Short list on purpose -- it is easier to justify
# by reading than a 400-word list copied from a library.
STOPWORDS = frozenset("""
a an and are as at be been but by can could do does for from get got had has have he her him his
i if in into is it its me my no not of on or our out she so some that the their them then there
these they this those to too up us was we were what when which who will with would you your
""".split())

# Query words that imply an energy level, and the nudge each one applies.
ENERGY_CUES = {
    "sleep": -0.20, "sleepy": -0.20, "meditation": -0.20, "meditate": -0.20,
    "calm": -0.12, "quiet": -0.12, "gentle": -0.12, "soothing": -0.12, "relax": -0.10,
    "relaxing": -0.10, "background": -0.10, "unwind": -0.12, "winding": -0.10,
    "mellow": -0.10, "soft": -0.10, "slow": -0.10,
    "study": -0.05, "studying": -0.05, "focus": -0.05, "reading": -0.08,
    "upbeat": 0.12, "energetic": 0.15, "energy": 0.10, "hype": 0.18, "pumped": 0.18,
    "gym": 0.18, "workout": 0.18, "exercise": 0.15, "running": 0.15, "run": 0.12,
    "sprint": 0.18, "party": 0.18, "dance": 0.15, "dancing": 0.15, "festival": 0.15,
    "loud": 0.12, "fast": 0.12, "intense": 0.12,
}

# Query words that imply a mood. Each hit is one vote for that mood.
MOOD_CUES = {
    "chill": ["chill", "calm", "quiet", "mellow", "soothing", "background", "unwind", "sleep"],
    "focused": ["study", "studying", "focus", "focused", "concentrate", "concentration",
                "work", "homework", "revision", "coding", "essay", "deep"],
    "happy": ["happy", "upbeat", "cheerful", "sunny", "joyful", "celebrate", "celebration",
              "party", "euphoric", "uplifting", "fun"],
    "intense": ["intense", "gym", "workout", "exercise", "hard", "aggressive", "angry",
                "sprint", "heavy", "pumped", "hype"],
    "moody": ["moody", "melancholy", "sad", "dark", "night", "rainy", "nostalgic",
              "atmospheric", "cinematic"],
    "relaxed": ["relaxed", "warm", "dinner", "cooking", "cafe", "coffee", "sunday",
                "afternoon", "hammock"],
}

# Phrases meaning "keep it clean". Checked as substrings against the raw query.
CLEAN_CUES = (
    "clean", "no explicit", "nothing explicit", "not explicit", "no swearing", "family",
    "kids", "children", "office", "shared", "safe for work", "sfw", "work-appropriate",
)

# Phrases asking for acoustic / organic instrumentation.
ACOUSTIC_CUES = (
    "acoustic", "real instrument", "unplugged", "organic", "guitar", "piano",
    "no synths", "nothing electronic", "not electronic",
)


def tokenize(text: str) -> List[str]:
    """Lowercase, split on non-letters, drop stopwords and 1-character tokens."""
    words = re.findall(r"[a-z']+", text.lower())
    return [w for w in words if len(w) > 1 and w not in STOPWORDS]


@dataclass
class Chunk:
    """One retrievable passage: a `## Heading` section of a corpus document."""
    doc: str                                    # e.g. "song_reviews.md"
    section: str                                # the heading text
    text: str                                   # the prose body
    meta: Dict[str, str] = field(default_factory=dict)   # the "- key: value" lines

    @property
    def source(self) -> str:
        return f"{self.doc}#{self.section}"

    def snippet(self, limit: int = 160) -> str:
        """First sentence-ish of the body, for quoting in an explanation."""
        flat = " ".join(self.text.split())
        if len(flat) <= limit:
            return flat
        cut = flat[:limit].rsplit(" ", 1)[0]
        return cut + "..."


def _parse_document(doc_name: str, raw: str) -> List[Chunk]:
    """Split one markdown file into chunks on `## ` headings, pulling out metadata lines."""
    chunks: List[Chunk] = []
    # Ignore everything before the first "## " heading (the file's own preamble).
    for block in re.split(r"^##\s+", raw, flags=re.MULTILINE)[1:]:
        lines = block.splitlines()
        section = lines[0].strip()
        meta: Dict[str, str] = {}
        body: List[str] = []
        for line in lines[1:]:
            match = re.match(r"^-\s*([a-z_]+)\s*:\s*(.+)$", line.strip())
            if match:
                meta[match.group(1)] = match.group(2).strip()
            else:
                body.append(line)
        text = "\n".join(body).strip()
        if text:
            chunks.append(Chunk(doc=doc_name, section=section, text=text, meta=meta))
    return chunks


def load_corpus(docs_dir: str = DOCS_DIR) -> List[Chunk]:
    """
    Load and chunk every markdown document in `docs_dir`.

    Guardrail: a missing or empty corpus is rejected rather than silently producing an
    index that matches nothing.
    """
    if not os.path.isdir(docs_dir):
        _reject(f"Document corpus directory not found at '{docs_dir}'. Run from the project root.")

    chunks: List[Chunk] = []
    for name in sorted(os.listdir(docs_dir)):
        if not name.endswith(".md"):
            continue
        path = os.path.join(docs_dir, name)
        try:
            with open(path, encoding="utf-8") as f:
                raw = f.read()
        except OSError as exc:
            _reject(f"Corpus document '{path}' could not be read: {exc}")
        chunks.extend(_parse_document(name, raw))

    if not chunks:
        _reject(f"Document corpus at '{docs_dir}' produced no chunks -- nothing to retrieve.")

    logging.info("Loaded %d chunk(s) from %s", len(chunks), docs_dir)
    return chunks


class TfidfIndex:
    """
    A small TF-IDF index with cosine similarity.

    Weighting is sublinear tf times smoothed idf, then L2-normalised per chunk, so a long
    document cannot outrank a short one just by repeating a word. All of it is a few lines
    of arithmetic on dictionaries and can be checked by hand.
    """

    def __init__(self, chunks: Sequence[Chunk]):
        if not chunks:
            _reject("Cannot build a retrieval index from zero chunks.")
        self.chunks: List[Chunk] = list(chunks)

        # Index the heading and the metadata values alongside the body: the section title
        # ("Library Rain") and its genre are strong signals that belong in the vector.
        token_lists = [
            tokenize(f"{c.section} {' '.join(c.meta.values())} {c.text}") for c in self.chunks
        ]

        doc_freq: Dict[str, int] = {}
        for tokens in token_lists:
            for term in set(tokens):
                doc_freq[term] = doc_freq.get(term, 0) + 1

        total = len(self.chunks)
        self.idf: Dict[str, float] = {
            term: math.log((total + 1) / (df + 1)) + 1.0 for term, df in doc_freq.items()
        }
        self.vectors: List[Dict[str, float]] = [self._vector(t) for t in token_lists]

    def _vector(self, tokens: Sequence[str]) -> Dict[str, float]:
        """Sublinear-tf * idf, L2-normalised. Terms absent from the corpus are dropped."""
        counts: Dict[str, int] = {}
        for term in tokens:
            counts[term] = counts.get(term, 0) + 1

        vector = {
            term: (1.0 + math.log(count)) * self.idf[term]
            for term, count in counts.items()
            if term in self.idf
        }
        norm = math.sqrt(sum(w * w for w in vector.values()))
        if norm == 0:
            return {}
        return {term: w / norm for term, w in vector.items()}

    def search(self, query: str, k: int = 5,
               doc_filter: Optional[str] = None) -> List[Tuple[Chunk, float]]:
        """Return the top-k (chunk, cosine similarity) for a query, best first."""
        if not isinstance(query, str) or not query.strip():
            _reject("Retrieval query must be a non-empty string.")
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            _reject(f"Retrieval k must be an integer of at least 1, got '{k}'.")

        q_vector = self._vector(tokenize(query))
        if not q_vector:
            return []

        scored: List[Tuple[Chunk, float]] = []
        for chunk, vector in zip(self.chunks, self.vectors):
            if doc_filter and chunk.doc != doc_filter:
                continue
            # Both vectors are unit length, so the dot product IS the cosine.
            similarity = sum(weight * vector.get(term, 0.0) for term, weight in q_vector.items())
            if similarity > 0:
                scored.append((chunk, similarity))

        scored.sort(key=lambda pair: (-pair[1], pair[0].source))
        return scored[:k]


# --- turning retrieved documents into a structured profile -------------------------------

def _genre_energy_ranges(chunks: Sequence[Chunk]) -> Dict[str, Tuple[float, float]]:
    """Read `typical_energy: 0.35-0.45` out of the genre guide chunks."""
    ranges: Dict[str, Tuple[float, float]] = {}
    for chunk in chunks:
        genre = chunk.meta.get("genre")
        raw = chunk.meta.get("typical_energy")
        if not genre or not raw:
            continue
        match = re.match(r"\s*([0-9.]+)\s*-\s*([0-9.]+)\s*$", raw)
        if match:
            ranges[genre] = (float(match.group(1)), float(match.group(2)))
    return ranges


def adjacent_genres(chunks: Sequence[Chunk], genre: str) -> List[str]:
    """
    Neighbouring genres for `genre`, from the genre guide's `adjacent` field.

    This knowledge exists nowhere in songs.csv -- genre matching there is exact or nothing.
    The agent uses it to widen a search when a genre is too thin to fill a playlist.
    """
    for chunk in chunks:
        if chunk.meta.get("genre") == genre and "adjacent" in chunk.meta:
            return [g.strip() for g in chunk.meta["adjacent"].split(",") if g.strip()]
    return []


@dataclass
class InferredProfile:
    """A structured profile derived from free text, with the evidence that produced it."""
    prefs: Dict
    evidence: List[Tuple[Chunk, float]]
    notes: List[str]

    def cited_sources(self) -> List[str]:
        return [chunk.source for chunk, _score in self.evidence]


def infer_profile(query: str, index: TfidfIndex, k: int = 6) -> InferredProfile:
    """
    Build a structured taste profile from a free-text request.

    Genre comes from a similarity-weighted vote across the retrieved chunks' `genre`
    metadata; energy starts from the winning genre's documented range and is nudged by
    explicit cues in the query; mood is a keyword vote backed up by the genre guide's
    `typical_moods`. Every decision is recorded in `notes` so the inference is auditable.
    """
    if not isinstance(query, str) or not query.strip():
        _reject("Request text must be a non-empty string.")

    hits = index.search(query, k=k)
    notes: List[str] = []
    lowered = query.lower()

    # --- genre: similarity-weighted vote over retrieved chunks ---
    genre_votes: Dict[str, float] = {}
    for chunk, score in hits:
        genre = chunk.meta.get("genre")
        if genre:
            genre_votes[genre] = genre_votes.get(genre, 0.0) + score

    # An explicit genre name in the query outranks the vote -- if someone says "jazz",
    # believe them rather than out-voting them with prose similarity.
    all_genres = {c.meta["genre"] for c in index.chunks if "genre" in c.meta}
    # Longest first, so "indie pop" is preferred over the "pop" inside it.
    named = [g for g in sorted(all_genres, key=len, reverse=True) if g in lowered]

    if named:
        genre = named[0]
        notes.append(f"genre '{genre}' named directly in the request")
    elif genre_votes:
        genre = max(genre_votes, key=lambda g: genre_votes[g])
        top = ", ".join(f"{g} {v:.2f}" for g, v in
                        sorted(genre_votes.items(), key=lambda kv: -kv[1])[:3])
        notes.append(f"genre '{genre}' won the retrieval vote ({top})")
    else:
        genre = None
        notes.append("no genre could be inferred from the corpus")

    # --- energy: documented range for the genre, nudged by query cues ---
    ranges = _genre_energy_ranges(index.chunks)
    if genre and genre in ranges:
        low, high = ranges[genre]
        energy = (low + high) / 2
        notes.append(f"energy {energy:.2f} = midpoint of {genre} range {low}-{high}")
    else:
        energy = 0.5
        notes.append("energy defaulted to 0.50 (no documented range)")

    query_tokens = set(tokenize(query))
    nudge = sum(delta for word, delta in ENERGY_CUES.items() if word in query_tokens)
    if nudge:
        energy = max(0.0, min(1.0, energy + nudge))
        notes.append(f"energy nudged {nudge:+.2f} by wording cues -> {energy:.2f}")

    # --- mood: keyword vote, then the genre guide as a tie-breaker ---
    mood_votes = {
        mood: sum(1 for cue in cues if cue in query_tokens)
        for mood, cues in MOOD_CUES.items()
    }
    best = max(mood_votes.values())
    if best > 0:
        mood = max(mood_votes, key=lambda m: mood_votes[m])
        notes.append(f"mood '{mood}' from {best} wording cue(s)")
    else:
        documented = [
            m.strip()
            for chunk in index.chunks
            if chunk.meta.get("genre") == genre and chunk.meta.get("typical_moods")
            for m in chunk.meta["typical_moods"].split(",")
        ]
        mood = documented[0] if documented else None
        notes.append(f"mood '{mood}' taken from the {genre} guide's typical moods"
                     if mood else "no mood could be inferred")

    # --- boolean preferences from explicit wording ---
    likes_acoustic = any(cue in lowered for cue in ACOUSTIC_CUES) or genre in {
        "acoustic", "jazz", "lofi", "ambient"}
    allow_explicit = not any(cue in lowered for cue in CLEAN_CUES)
    if not allow_explicit:
        notes.append("explicit content excluded: the request asked for clean audio")

    prefs = {
        "genre": genre,
        "mood": mood,
        "energy": round(energy, 2),
        "likes_acoustic": likes_acoustic,
        "allow_explicit": allow_explicit,
    }
    logging.info("Inferred profile %s from request %r", prefs, query)
    return InferredProfile(prefs=prefs, evidence=hits, notes=notes)


# --- retrieval-augmented ranking ----------------------------------------------------------

def _song_key(song: Dict) -> str:
    return str(song.get("title", "")).strip().lower()


def document_support(index: TfidfIndex, query: str,
                     per_song: int = 3) -> Dict[str, Tuple[float, Chunk]]:
    """
    Best-matching chunk per song title, for the given query.

    Returns {lowercased title: (similarity, chunk)}. Only chunks that name a `title` in
    their metadata can support a song, so an artist profile lifts every song by that
    artist only through the separate genre/artist signals, not by accident.
    """
    support: Dict[str, Tuple[float, Chunk]] = {}
    for chunk, score in index.search(query, k=len(index.chunks)):
        title = chunk.meta.get("title")
        if not title:
            continue
        key = title.strip().lower()
        if key not in support or score > support[key][0]:
            support[key] = (score, chunk)
    return support


def recommend_with_knowledge(query: str, songs: List[Dict], index: TfidfIndex,
                             k: int = 5,
                             knowledge_weight: float = KNOWLEDGE_WEIGHT,
                             ) -> Tuple[List[Tuple[Dict, float, List[str]]], InferredProfile]:
    """
    Rank songs for a free-text request, using retrieval twice.

    First to infer a structured profile (so the existing weighted scorer can run at all),
    then as an extra scoring signal: each song gains `knowledge_weight * similarity` from
    its best-matching document, and the matching sentence is quoted in its reasons.

    The bonus is applied at rank time rather than inside `_score()`, for the same reason
    the diversity penalty is: it depends on the request as a whole, not on the song alone.
    """
    validate_catalog(songs)
    profile = infer_profile(query, index)
    support = document_support(index, query)

    scored: List[Tuple[Dict, float, List[str]]] = []
    for song in songs:
        base, reasons = score_song(profile.prefs, song)
        reasons = list(reasons)
        similarity, chunk = support.get(_song_key(song), (0.0, None))
        bonus = knowledge_weight * similarity
        if chunk is not None and bonus >= 0.01:
            reasons.append(
                f"document match {similarity:.2f} in {chunk.source} (+{bonus:.2f}): "
                f"\"{chunk.snippet(110)}\""
            )
        scored.append((song, base + bonus, reasons))

    scored.sort(key=lambda item: -item[1])
    return scored[:k], profile


# --- the "before" baseline, for an honest comparison --------------------------------------

def naive_profile_from_text(query: str, known_genres: Sequence[str],
                            known_moods: Sequence[str]) -> Dict:
    """
    What the system could do with free text BEFORE retrieval existed: scan for a literal
    genre or mood word and otherwise fall back to a neutral default.

    This is not a strawman -- it is the only thing available without a corpus, because
    songs.csv contains no vocabulary linking "late-night studying" to "lofi".
    """
    lowered = query.lower()
    genre = next((g for g in sorted(known_genres, key=len, reverse=True) if g in lowered), None)
    mood = next((m for m in sorted(known_moods, key=len, reverse=True) if m in lowered), None)
    return {
        "genre": genre,
        "mood": mood,
        "energy": 0.5,               # no basis for anything else
        "likes_acoustic": False,
        "allow_explicit": True,      # cannot detect "keep it clean" without cues
    }


def compare_before_after(query: str, songs: List[Dict], index: TfidfIndex,
                         k: int = 5) -> Dict:
    """Rank the same request both ways and return a structured comparison."""
    from src.recommender import recommend_songs

    genres = sorted({s["genre"] for s in songs})
    moods = sorted({s["mood"] for s in songs})

    naive_prefs = naive_profile_from_text(query, genres, moods)
    naive_results = recommend_songs(naive_prefs, songs, k=k)

    rag_results, profile = recommend_with_knowledge(query, songs, index, k=k)

    return {
        "query": query,
        "before": {
            "profile": naive_prefs,
            "confidence": calculate_confidence_score(naive_results),
            "titles": [s["title"] for s, _sc, _r in naive_results],
            "rows": [(s["title"], s["artist"], s["genre"], round(sc, 2))
                     for s, sc, _r in naive_results],
        },
        "after": {
            "profile": profile.prefs,
            "notes": profile.notes,
            "sources": profile.cited_sources(),
            "confidence": calculate_confidence_score(rag_results),
            "titles": [s["title"] for s, _sc, _r in rag_results],
            "rows": [(s["title"], s["artist"], s["genre"], round(sc, 2))
                     for s, sc, _r in rag_results],
        },
    }


DEMO_QUERIES = (
    "something calm for late-night studying",
    "upbeat music for the gym, keep it clean",
    "rainy afternoon jazz for cooking dinner",
    "atmospheric music for driving alone at night",
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    queries = [" ".join(argv)] if argv else list(DEMO_QUERIES)

    songs = load_songs(os.path.join("data", "songs.csv"))
    index = TfidfIndex(load_corpus())
    print(f"Indexed {len(index.chunks)} chunks from {DOCS_DIR}/ "
          f"across {len({c.doc for c in index.chunks})} documents.\n")

    for query in queries:
        report = compare_before_after(query, songs, index)
        banner = f'REQUEST: "{query}"'
        print(banner)
        print("=" * len(banner))

        print("\nRetrieved evidence:")
        for chunk, score in infer_profile(query, index).evidence[:4]:
            print(f"  {score:.3f}  {chunk.source}")

        print("\nHow the profile was inferred:")
        for note in report["after"]["notes"]:
            print(f"  - {note}")

        for label in ("before", "after"):
            side = report[label]
            heading = ("BEFORE (keyword scan, no corpus)" if label == "before"
                       else "AFTER  (retrieval-augmented)")
            print(f"\n-- {heading} --")
            print(f"   profile: {side['profile']}")
            print(f"   confidence: {side['confidence']:.2f}")
            for rank, (title, artist, genre, score) in enumerate(side["rows"], start=1):
                print(f"   {rank}. {title:<20} ({artist}, {genre})  {score:.2f}")

        overlap = set(report["before"]["titles"]) & set(report["after"]["titles"])
        print(f"\n   overlap between the two lists: {len(overlap)} of "
              f"{len(report['after']['titles'])} songs\n")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RecommendationGuardrailError as exc:
        print(f"RecommendationGuardrailError: {exc}")
        sys.exit(2)
