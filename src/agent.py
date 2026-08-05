"""
Agentic workflow (the multi-step reasoning enhancement).

`recommend_songs()` is a single shot: score, sort, return. It cannot notice that its own
answer is weak and do something about it. This module wraps the same engine in an agent
loop that can:

  * state a plan up front (the goals a good answer has to satisfy),
  * choose which tool to call next by inspecting the current state,
  * observe each tool's result,
  * and re-plan -- widening the genre search, enforcing a clean-audio constraint, or
    capping one artist's share -- before deciding it is finished.

The policy is rule-based, not a language model. Every branch is an `if` I wrote and can
point at, which is deliberate: the whole project's argument is that a system you can audit
by hand beats one you have to trust. What makes it *agentic* is the structure -- planning,
tool selection, observation, re-planning, and explicit termination criteria -- not the
presence of a neural network.

Termination is guaranteed two ways: every remedial action sets a flag so it can fire at
most once, and the loop is hard-capped at MAX_STEPS.

Run it:
    python -m src.agent "upbeat gym music, nothing explicit"
    python -m src.agent --all        # every demo scenario, writing trace files
"""

import logging
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from src.knowledge import (
    KNOWLEDGE_WEIGHT,
    TfidfIndex,
    adjacent_genres,
    document_support,
    infer_profile,
    load_corpus,
)
from src.recommender import (
    RecommendationGuardrailError,
    _reject,
    calculate_confidence_score,
    load_songs,
    score_song,
    validate_catalog,
)

# --- goal thresholds the agent is trying to satisfy ---------------------------------------
MIN_CONFIDENCE = 0.55        # below this, the answer is too weak to hand over as-is
MAX_PER_ARTIST = 2           # no artist may hold more than this many slots
MAX_STEPS = 12               # hard cap; the loop cannot run forever
ADJACENT_GENRE_CREDIT = 1.0  # partial credit for a neighbouring genre (half of GENRE_WEIGHT)

TRACE_DIR = "logs"


@dataclass
class TraceStep:
    """One turn of the loop: what the agent saw, chose, and learned."""
    number: int
    observation: str
    thought: str
    tool: str
    args: Dict
    result: str
    decision: str


@dataclass
class AgentState:
    """Everything the planner inspects when deciding what to do next."""
    request: str
    k: int
    songs: List[Dict]
    index: TfidfIndex

    prefs: Optional[Dict] = None
    evidence: List[Tuple[object, float]] = field(default_factory=list)
    inference_notes: List[str] = field(default_factory=list)
    candidates: List[Tuple[Dict, float, List[str]]] = field(default_factory=list)
    confidence: Optional[float] = None

    # One-shot flags. Each remedial tool may fire at most once, which is what makes
    # termination provable rather than hopeful.
    widened: bool = False
    constraint_enforced: bool = False
    artist_capped: bool = False
    finished: bool = False

    trace: List[TraceStep] = field(default_factory=list)

    # -- derived observations the planner reads --

    def violations(self) -> List[str]:
        """Songs in the current shortlist that break a hard constraint."""
        if not self.prefs or self.prefs.get("allow_explicit", True):
            return []
        return [song["title"] for song, _sc, _r in self.candidates if song.get("explicit")]

    def worst_artist_count(self) -> int:
        if not self.candidates:
            return 0
        artists = [song.get("artist", "") for song, _sc, _r in self.candidates]
        return max(artists.count(a) for a in set(artists))

    def summary(self) -> str:
        return (f"profile={'set' if self.prefs else 'none'} "
                f"candidates={len(self.candidates)} "
                f"confidence={'n/a' if self.confidence is None else f'{self.confidence:.2f}'} "
                f"violations={len(self.violations())} "
                f"max_per_artist={self.worst_artist_count()}")


# --- tools -------------------------------------------------------------------------------
# Each tool takes the state, mutates it, and returns a one-line result string. That
# signature is the whole "tool contract" -- deliberately boring so the registry stays
# readable and adding a tool means writing one function.

def tool_retrieve_documents(state: AgentState, **_) -> str:
    inferred = infer_profile(state.request, state.index)
    state.evidence = inferred.evidence
    state.inference_notes = inferred.notes
    state._pending_prefs = inferred.prefs        # type: ignore[attr-defined]
    top = ", ".join(f"{c.source} ({s:.2f})" for c, s in inferred.evidence[:3])
    return f"retrieved {len(inferred.evidence)} chunks; best: {top}"


def tool_infer_profile(state: AgentState, **_) -> str:
    prefs = getattr(state, "_pending_prefs", None)
    if prefs is None:
        prefs = infer_profile(state.request, state.index).prefs
    state.prefs = dict(prefs)
    return f"profile = {state.prefs}"


def _score_all(state: AgentState) -> List[Tuple[Dict, float, List[str]]]:
    """Score every song with the current profile, plus the retrieval bonus."""
    support = document_support(state.index, state.request)
    neighbours = set(adjacent_genres(state.index.chunks, state.prefs.get("genre") or ""))

    scored: List[Tuple[Dict, float, List[str]]] = []
    for song in state.songs:
        score, reasons = score_song(state.prefs, song)
        reasons = list(reasons)

        similarity, chunk = support.get(str(song.get("title", "")).strip().lower(), (0.0, None))
        bonus = KNOWLEDGE_WEIGHT * similarity
        if chunk is not None and bonus >= 0.01:
            score += bonus
            reasons.append(f"document match {similarity:.2f} in {chunk.source} (+{bonus:.2f})")

        # Partial credit for a neighbouring genre -- only after the agent has decided to
        # widen. songs.csv has no notion of genre similarity; this comes from the corpus.
        if state.widened and neighbours and song.get("genre") in neighbours:
            score += ADJACENT_GENRE_CREDIT
            reasons.append(
                f"adjacent genre to {state.prefs['genre']} (+{ADJACENT_GENRE_CREDIT:.1f}, "
                f"from genre_guide.md)"
            )

        scored.append((song, score, reasons))

    scored.sort(key=lambda item: -item[1])
    return scored


def _ranked_pool(state: AgentState) -> List[Tuple[Dict, float, List[str]]]:
    """
    The candidate pool every tool must build from.

    Once a hard constraint has been enforced it has to stay enforced: an earlier version
    re-scored from scratch inside `widen_genre`, which quietly re-admitted the explicit
    songs `enforce_clean_audio` had just removed. The planner would not catch it either,
    because the one-shot flag stops the constraint firing twice. The evaluation harness
    caught it. Filtering here, in one place, is what makes the guarantee hold.
    """
    ranked = _score_all(state)
    if state.constraint_enforced:
        ranked = [entry for entry in ranked if not entry[0].get("explicit")]
    return ranked


def tool_search_catalog(state: AgentState, **_) -> str:
    ranked = _ranked_pool(state)
    state.candidates = ranked[:state.k]
    titles = ", ".join(song["title"] for song, _sc, _r in state.candidates)
    return f"top {len(state.candidates)}: {titles}"


def tool_check_confidence(state: AgentState, **_) -> str:
    state.confidence = calculate_confidence_score(state.candidates)
    verdict = "meets" if state.confidence >= MIN_CONFIDENCE else "below"
    return f"confidence {state.confidence:.2f} ({verdict} the {MIN_CONFIDENCE:.2f} floor)"


def tool_widen_genre(state: AgentState, **_) -> str:
    """Grant partial credit to neighbouring genres, using the corpus's `adjacent` field."""
    genre = state.prefs.get("genre") or ""
    neighbours = adjacent_genres(state.index.chunks, genre)
    state.widened = True
    state.confidence = None          # the shortlist changed; the old number is stale
    if not neighbours:
        return f"no adjacent genres documented for '{genre}'; nothing to widen"
    ranked = _ranked_pool(state)
    state.candidates = ranked[:state.k]
    titles = ", ".join(song["title"] for song, _sc, _r in state.candidates)
    return (f"widened '{genre}' to include {', '.join(neighbours)}; new top {state.k}: "
            f"{titles}; confidence invalidated for re-measurement")


def tool_enforce_clean_audio(state: AgentState, **_) -> str:
    """Hard-drop explicit songs. The base scorer only penalises them by -3.0."""
    state.constraint_enforced = True
    removed = state.violations()
    ranked = [entry for entry in _score_all(state) if not entry[0].get("explicit")]
    state.candidates = ranked[:state.k]
    state.confidence = None
    return (f"removed {len(removed)} explicit song(s) ({', '.join(removed) or 'none'}); "
            f"backfilled from the next best clean matches")


def tool_cap_artist_share(state: AgentState, **_) -> str:
    """Walk the ranked list and skip any artist that already holds MAX_PER_ARTIST slots."""
    state.artist_capped = True
    state.confidence = None
    ranked = _ranked_pool(state)

    kept: List[Tuple[Dict, float, List[str]]] = []
    counts: Dict[str, int] = {}
    skipped: List[str] = []
    for song, score, reasons in ranked:
        artist = song.get("artist", "")
        if counts.get(artist, 0) >= MAX_PER_ARTIST:
            skipped.append(song["title"])
            continue
        counts[artist] = counts.get(artist, 0) + 1
        kept.append((song, score, list(reasons) + [
            f"kept under the {MAX_PER_ARTIST}-per-artist cap"]))
        if len(kept) == state.k:
            break

    state.candidates = kept
    return (f"capped at {MAX_PER_ARTIST} songs per artist; "
            f"skipped {len(skipped)} ({', '.join(skipped[:3]) or 'none'})")


def tool_finalize(state: AgentState, **_) -> str:
    state.finished = True
    return f"answer accepted with {len(state.candidates)} song(s)"


TOOLS: Dict[str, Callable[..., str]] = {
    "retrieve_documents": tool_retrieve_documents,
    "infer_profile": tool_infer_profile,
    "search_catalog": tool_search_catalog,
    "check_confidence": tool_check_confidence,
    "widen_genre": tool_widen_genre,
    "enforce_clean_audio": tool_enforce_clean_audio,
    "cap_artist_share": tool_cap_artist_share,
    "finalize": tool_finalize,
}


# --- planner ------------------------------------------------------------------------------

def plan_goals(request: str, k: int) -> List[str]:
    """The agent states what a good answer must satisfy before it does any work."""
    return [
        f"return exactly {k} songs for the request {request!r}",
        "derive a structured profile from the request (it arrives as free text)",
        f"reach a confidence of at least {MIN_CONFIDENCE:.2f}, widening the genre if needed",
        "honour a clean-audio request as a hard filter, not a score penalty",
        f"let no single artist hold more than {MAX_PER_ARTIST} of the {k} slots",
    ]


def next_action(state: AgentState) -> Tuple[str, Dict, str]:
    """
    Decide the next tool call. Returns (tool name, args, the reason for choosing it).

    Ordered most-fundamental-first: you cannot check confidence before you have
    candidates, and you cannot rank candidates before you have a profile.
    """
    if not state.evidence:
        return ("retrieve_documents", {"query": state.request},
                "The request is free text, so nothing can be scored until the corpus is "
                "searched for what it refers to.")

    if state.prefs is None:
        return ("infer_profile", {},
                "Retrieval found relevant documents; convert their metadata into the "
                "structured profile the scorer needs.")

    if not state.candidates:
        return ("search_catalog", {"k": state.k},
                "A profile exists, so the catalog can now be scored and ranked.")

    violations = state.violations()
    if violations and not state.constraint_enforced:
        return ("enforce_clean_audio", {"drop": violations},
                f"The request asked for clean audio but {len(violations)} explicit song(s) "
                f"survived the -3.0 penalty. A stated constraint has to be a filter.")

    if state.confidence is None:
        return ("check_confidence", {},
                "A shortlist exists; measure whether it is actually strong enough to return.")

    if state.confidence < MIN_CONFIDENCE and not state.widened:
        return ("widen_genre", {"genre": state.prefs.get("genre")},
                f"Confidence {state.confidence:.2f} is below the {MIN_CONFIDENCE:.2f} floor. "
                f"The catalog is probably thin for this genre, so allow neighbouring genres "
                f"partial credit and re-rank.")

    if state.worst_artist_count() > MAX_PER_ARTIST and not state.artist_capped:
        return ("cap_artist_share", {"cap": MAX_PER_ARTIST},
                f"One artist holds {state.worst_artist_count()} of {state.k} slots, which is "
                f"a worse list even though the scores are correct.")

    reason = "All goals are satisfied."
    if state.confidence is not None and state.confidence < MIN_CONFIDENCE:
        reason = (f"Confidence {state.confidence:.2f} is still below the floor, but the genre "
                  f"has already been widened and no further remedy is available. Returning "
                  f"the best available answer with the weakness recorded.")
    return ("finalize", {}, reason)


def run_agent(request: str, songs: List[Dict], index: TfidfIndex, k: int = 5) -> AgentState:
    """Plan, then loop: choose a tool, call it, observe, re-plan, until finished."""
    if not isinstance(request, str) or not request.strip():
        _reject("Agent request must be a non-empty string.")
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        _reject(f"Agent k must be an integer of at least 1, got '{k}'.")
    validate_catalog(songs)

    state = AgentState(request=request, k=k, songs=songs, index=index)
    logging.info("Agent starting for request %r with a %d-step budget", request, MAX_STEPS)

    while not state.finished:
        if len(state.trace) >= MAX_STEPS:
            logging.warning("Agent hit its %d-step budget; finalising early", MAX_STEPS)
            state.trace.append(TraceStep(
                number=len(state.trace) + 1,
                observation=state.summary(),
                thought=f"Step budget of {MAX_STEPS} reached.",
                tool="finalize", args={},
                result="stopped on the step budget",
                decision="Returned the best answer found so far.",
            ))
            state.finished = True
            break

        observation = state.summary()
        tool_name, args, thought = next_action(state)
        result = TOOLS[tool_name](state, **args)
        state.trace.append(TraceStep(
            number=len(state.trace) + 1,
            observation=observation,
            thought=thought,
            tool=tool_name,
            args=args,
            result=result,
            decision=state.summary(),
        ))
        logging.info("Agent step %d: %s -> %s", len(state.trace), tool_name, result)

    return state


# --- trace rendering ----------------------------------------------------------------------

def render_trace(state: AgentState) -> str:
    """The reasoning trace as markdown, suitable for committing to logs/."""
    lines = [
        f"## Request: \"{state.request}\"",
        "",
        f"- Steps taken: **{len(state.trace)}** of a {MAX_STEPS}-step budget",
        f"- Tools called: {', '.join(step.tool for step in state.trace)}",
        f"- Final confidence: "
        f"{'n/a' if state.confidence is None else f'{state.confidence:.2f}'}",
        "",
        "### Plan (stated before any tool ran)",
        "",
    ]
    lines += [f"{i}. {goal}" for i, goal in enumerate(plan_goals(state.request, state.k), 1)]
    lines += ["", "### Reasoning trace", ""]

    for step in state.trace:
        lines += [
            f"**Step {step.number} - `{step.tool}`**",
            "",
            f"- *State before:* `{step.observation}`",
            f"- *Why this tool:* {step.thought}",
            f"- *Arguments:* `{step.args}`",
            f"- *Result:* {step.result}",
            f"- *State after:* `{step.decision}`",
            "",
        ]

    if state.inference_notes:
        lines += ["### How the profile was inferred", ""]
        lines += [f"- {note}" for note in state.inference_notes]
        lines.append("")

    lines += ["### Final answer", "", "| # | Title | Artist | Genre | Score |",
              "| --- | --- | --- | --- | --- |"]
    for rank, (song, score, _reasons) in enumerate(state.candidates, start=1):
        lines.append(f"| {rank} | {song['title']} | {song['artist']} | "
                     f"{song['genre']} | {score:.2f} |")
    lines.append("")
    return "\n".join(lines)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48] or "request"


def write_trace(state: AgentState, trace_dir: str = TRACE_DIR) -> str:
    """Write one trace file and return its path."""
    os.makedirs(trace_dir, exist_ok=True)
    path = os.path.join(trace_dir, f"agent_trace_{_slug(state.request)}.md")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# Agent reasoning trace\n\n"
                f"Generated by `python -m src.agent`. The policy is rule-based; see "
                f"`src/agent.py` for the planner.\n\n")
        f.write(render_trace(state))
    return path


# Chosen so that between them every remedial tool fires at least once:
# widen_genre (synthwave), cap_artist_share (lofi), enforce_clean_audio (rock).
DEMO_REQUESTS = (
    "upbeat gym music, nothing explicit",
    "something calm for late-night studying",
    "retro synthwave for a night drive",
    "chill instrumental background music for deep work",
    "aggressive rock for lifting weights, keep it clean",
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    write_all = "--all" in argv
    argv = [a for a in argv if a != "--all"]

    requests = [" ".join(argv)] if argv else list(DEMO_REQUESTS)
    songs = load_songs(os.path.join("data", "songs.csv"))
    index = TfidfIndex(load_corpus())

    written: List[str] = []
    for request in requests:
        state = run_agent(request, songs, index, k=5)
        print(render_trace(state))
        print("-" * 78)
        if write_all or len(requests) > 1:
            written.append(write_trace(state))

    if written:
        print("\nWrote trace files:")
        for path in written:
            print(f"  {path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RecommendationGuardrailError as exc:
        print(f"RecommendationGuardrailError: {exc}")
        sys.exit(2)
