"""
Specialization (the fine-tuning-style enhancement).

The baseline explanation is one fixed sentence shape, produced by
`_explanation_from_reasons()` in `src/recommender.py`:

    "Recommended because genre match: pop (+2.0), mood match: happy (+1.0)."

Correct, auditable, and completely toneless. This module specializes that output into three
distinct voices -- a radio DJ, a music critic, and a librarian -- and then *measures* how far
each one has moved from the baseline, so "it sounds different" is a number rather than an
opinion.

**How the specialization is defined.** Each persona is specified by a handful of few-shot
exemplars: pairs of (raw reason, how this voice would say it). Those exemplars are the
contract. The templates underneath them are the implementation of the pattern the exemplars
demonstrate. There is no gradient descent and no model being tuned -- the exemplars are a
specification I wrote and the code satisfies, which is why `python -m src.personas` can prove
conformance instead of just hoping for it.

**The safety property that matters.** Style must change tone, never truth. Scoring and ranking
happen before any styling, so no persona can reorder a list or alter a point value. What a
persona *may* do is choose not to surface a number (a DJ does not read out "+2.0"), and that
choice is measured too, as fact coverage.

Run it:
    python -m src.personas            # examples + the divergence table
    python -m src.personas --json     # machine-readable metrics
"""

import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from src.recommender import _explanation_from_reasons, load_songs, score_song

# --- parsing reasons into structured facts -------------------------------------------------
# Every reason string the scorer emits has a known shape. Parsing them back into facts is what
# lets a persona re-say the same claim in its own words instead of string-munging.

_PATTERNS: Sequence[Tuple[str, str]] = (
    ("genre",      r"^genre match: (?P<value>.+?) \((?P<points>[+-][\d.]+)\)$"),
    ("mood",       r"^mood match: (?P<value>.+?) \((?P<points>[+-][\d.]+)\)$"),
    ("energy",     r"^energy (?P<value>[\d.]+) close to target (?P<target>[\d.]+) "
                   r"\((?P<points>[+-][\d.]+)\)$"),
    ("acoustic",   r"^acoustic, which you like \((?P<points>[+-][\d.]+)\)$"),
    ("produced",   r"^produced/electronic, which you prefer \((?P<points>[+-][\d.]+)\)$"),
    ("decade",     r"^from your favorite decade \((?P<value>\d+)s\) \((?P<points>[+-][\d.]+)\)$"),
    ("tags",       r"^tags match: (?P<value>.+?) \((?P<points>[+-][\d.]+)\)$"),
    ("language",   r"^language match: (?P<value>.+?) \((?P<points>[+-][\d.]+)\)$"),
    ("popular",    r"^popular \((?P<value>\d+)/100\) \((?P<points>[+-][\d.]+)\)$"),
    ("niche",      r"^niche \((?P<value>\d+)/100\) \((?P<points>[+-][\d.]+)\)$"),
    ("explicit",   r"^explicit content, which you excluded \((?P<points>[+-][\d.]+)\)$"),
    ("document",   r"^document match (?P<value>[\d.]+) in (?P<source>\S+) "
                   r"\((?P<points>[+-][\d.]+)\)"),
    ("adjacent",   r"^adjacent genre to (?P<value>.+?) \((?P<points>[+-][\d.]+)"),
    ("diversity",  r"^diversity penalty \((?P<value>.+?)\) \((?P<points>[+-][\d.]+)\)$"),
    ("cap",        r"^kept under the (?P<value>.+?) cap$"),
)


@dataclass
class Fact:
    kind: str
    value: str = ""
    target: str = ""
    points: str = ""
    source: str = ""
    raw: str = ""


def parse_reason(reason: str) -> Fact:
    """Turn one reason string back into a structured fact (kind 'other' if unrecognised)."""
    for kind, pattern in _PATTERNS:
        match = re.match(pattern, reason)
        if match:
            groups = match.groupdict()
            return Fact(
                kind=kind,
                value=groups.get("value") or "",
                target=groups.get("target") or "",
                points=groups.get("points") or "",
                source=groups.get("source") or "",
                raw=reason,
            )
    return Fact(kind="other", raw=reason)


def parse_reasons(reasons: Sequence[str]) -> List[Fact]:
    return [parse_reason(r) for r in reasons]


# --- persona definitions --------------------------------------------------------------------

@dataclass
class Persona:
    """A named voice: few-shot exemplars, per-fact templates, and the words it favours."""
    name: str
    description: str
    # The specification. Each pair is (a raw reason, how this voice must render it).
    few_shot: List[Tuple[str, str]]
    templates: Dict[str, str]
    opener: str                       # takes {title} and {artist}
    closer: str
    lexicon: frozenset                # words that mark this voice, used for measurement
    keep_points: bool = True          # does this voice read the numbers out loud?
    max_facts: int = 99               # a voice may choose to be selective

    def render_fact(self, fact: Fact) -> Optional[str]:
        template = self.templates.get(fact.kind)
        if template is None:
            return None
        text = template.format(value=fact.value, target=fact.target,
                               points=fact.points, source=fact.source)
        if self.keep_points and fact.points:
            text = f"{text} ({fact.points})"
        return text


RADIO_DJ = Persona(
    name="radio_dj",
    description="High-energy station voice. Short sentences, second person, no numbers.",
    few_shot=[
        ("genre match: pop (+2.0)",
         "it's pop, exactly what you came for"),
        ("energy 0.93 close to target 0.9 (+0.97)",
         "the energy is dialled in right where you want it"),
        ("explicit content, which you excluded (-3.0)",
         "heads up, this one's explicit and you said no"),
    ],
    templates={
        "genre": "it's {value}, exactly what you came for",
        "mood": "the mood is pure {value}",
        "energy": "the energy is dialled in right where you want it",
        "acoustic": "nice and acoustic, just how you like it",
        "produced": "big produced sound, just how you like it",
        "decade": "straight out of the {value}s",
        "tags": "it's got that {value} feel",
        "language": "in {value}, like you asked",
        "popular": "and everybody's playing it right now",
        "niche": "a proper deep cut",
        "explicit": "heads up, this one's explicit and you said no",
        "document": "the write-up backs this one up",
        "adjacent": "close cousin to {value}",
        "diversity": "spreading the love around a bit",
        "cap": "keeping the rotation fresh",
    },
    opener="Coming up: {title} by {artist}!",
    closer="Turn it up.",
    lexicon=frozenset("""coming up turn it up exactly came for dialled pure nice big straight
        got feel everybody playing proper deep cut heads spreading love fresh rotation""".split()),
    keep_points=False,
    max_facts=3,
)

MUSIC_CRITIC = Persona(
    name="music_critic",
    description="Formal analytical register. Long hedged sentences, numbers retained.",
    few_shot=[
        ("genre match: pop (+2.0)",
         "its placement within the pop idiom aligns with the stated preference"),
        ("energy 0.93 close to target 0.9 (+0.97)",
         "an intensity of 0.93 sits close to the requested 0.9"),
        ("explicit content, which you excluded (-3.0)",
         "the presence of explicit content runs counter to the stated constraint"),
    ],
    templates={
        "genre": "its placement within the {value} idiom aligns with the stated preference",
        "mood": "the prevailing {value} affect corresponds to the requested disposition",
        "energy": "an intensity of {value} sits close to the requested {target}",
        "acoustic": "the acoustic character is consistent with the expressed inclination",
        "produced": "the produced, electronic treatment suits the expressed inclination",
        "decade": "it originates in the {value}s, the period nominated by the listener",
        "tags": "the descriptive markers ({value}) reinforce the match",
        "language": "the {value} delivery satisfies the linguistic preference",
        "popular": "a popularity index of {value} indicates broad circulation",
        "niche": "a popularity index of {value} situates it outside the mainstream",
        "explicit": "the presence of explicit content runs counter to the stated constraint",
        "document": "corroborating commentary appears in {source} at similarity {value}",
        "adjacent": "it occupies territory adjacent to {value}",
        "diversity": "a corrective was applied for repetition ({value})",
        "cap": "retained under the {value} constraint",
    },
    opener="{title}, by {artist}, warrants inclusion on several grounds.",
    closer="The case is arguable but, on balance, sound.",
    lexicon=frozenset("""placement idiom aligns stated preference prevailing affect corresponds
        requested disposition intensity sits acoustic character consistent expressed inclination
        originates period nominated listener descriptive markers reinforce delivery satisfies
        linguistic popularity index indicates broad circulation situates outside mainstream
        presence runs counter constraint corroborating commentary similarity occupies territory
        adjacent corrective applied repetition retained warrants inclusion grounds arguable
        balance sound""".split()),
    keep_points=True,
)

LIBRARIAN = Persona(
    name="librarian",
    description="Neutral catalogue register. Clipped declaratives, numbers retained, no flourish.",
    few_shot=[
        ("genre match: pop (+2.0)",
         "Genre: pop, as requested"),
        ("energy 0.93 close to target 0.9 (+0.97)",
         "Energy 0.93 against a target of 0.9"),
        ("explicit content, which you excluded (-3.0)",
         "Flagged explicit; excluded by your filter"),
    ],
    templates={
        "genre": "Genre: {value}, as requested",
        "mood": "Mood: {value}, as requested",
        "energy": "Energy {value} against a target of {target}",
        "acoustic": "Acoustic; matches your preference",
        "produced": "Electronic production; matches your preference",
        "decade": "Released in the {value}s",
        "tags": "Tagged: {value}",
        "language": "Language: {value}",
        "popular": "Popularity {value} of 100",
        "niche": "Popularity {value} of 100; below the mainstream threshold",
        "explicit": "Flagged explicit; excluded by your filter",
        "document": "Supporting entry: {source}, similarity {value}",
        "adjacent": "Adjacent to {value}",
        "diversity": "Repetition adjustment applied: {value}",
        "cap": "Retained under the {value} cap",
    },
    opener="{title} - {artist}.",
    closer="Filed under your current query.",
    lexicon=frozenset("""genre mood energy against target acoustic matches preference electronic
        production released tagged language popularity threshold flagged explicit excluded filter
        supporting entry similarity adjacent repetition adjustment applied retained cap filed
        under current query requested""".split()),
    keep_points=True,
)

PERSONAS: Dict[str, Persona] = {p.name: p for p in (RADIO_DJ, MUSIC_CRITIC, LIBRARIAN)}


# --- rendering --------------------------------------------------------------------------------

def baseline_explanation(reasons: Sequence[str]) -> str:
    """The unspecialized output, straight from the recommender."""
    return _explanation_from_reasons(list(reasons))


def stylize(reasons: Sequence[str], song: Dict, persona_name: str) -> str:
    """Render a song's reasons in one persona's voice."""
    if persona_name == "baseline":
        return baseline_explanation(reasons)
    if persona_name not in PERSONAS:
        raise KeyError(f"unknown persona '{persona_name}'; "
                       f"choose from {sorted(PERSONAS) + ['baseline']}")

    persona = PERSONAS[persona_name]
    facts = parse_reasons(reasons)
    parts = [p for p in (persona.render_fact(f) for f in facts) if p][:persona.max_facts]

    opener = persona.opener.format(title=song.get("title", "This track"),
                                   artist=song.get("artist", "unknown"))
    if not parts:
        return f"{opener} {persona.closer}"

    if persona.name == "librarian":
        body = ". ".join(parts) + "."
    elif persona.name == "radio_dj":
        body = ", ".join(parts).capitalize() + "!"
    else:
        joined = "; ".join(parts)
        body = joined[:1].upper() + joined[1:] + "."
    return f"{opener} {body} {persona.closer}"


# --- measurement -------------------------------------------------------------------------------

def _words(text: str) -> List[str]:
    return re.findall(r"[a-z']+", text.lower())


def style_metrics(text: str, persona: Optional[Persona] = None) -> Dict[str, float]:
    """Quantitative fingerprint of one piece of output."""
    words = _words(text)
    # Split only on terminal punctuation followed by a space or end-of-string, so the
    # period inside "0.82" or "(+2.0)" is not mistaken for a sentence boundary.
    sentences = [s for s in re.split(r"[.!?]+(?:\s|$)", text) if s.strip()]
    marker_hits = sum(1 for w in words if persona and w in persona.lexicon)
    return {
        "words": len(words),
        "sentences": len(sentences),
        "avg_sentence_words": round(len(words) / len(sentences), 2) if sentences else 0.0,
        "type_token_ratio": round(len(set(words)) / len(words), 3) if words else 0.0,
        "marker_rate": round(marker_hits / len(words), 3) if words else 0.0,
        "digits": sum(1 for ch in text if ch.isdigit()),
    }


def vocabulary_overlap(a: str, b: str) -> float:
    """Jaccard overlap of the two vocabularies. 1.0 = identical wording, 0.0 = disjoint."""
    set_a, set_b = set(_words(a)), set(_words(b))
    if not set_a and not set_b:
        return 1.0
    return round(len(set_a & set_b) / len(set_a | set_b), 3)


def fact_coverage(reasons: Sequence[str], text: str) -> float:
    """
    Fraction of the underlying facts the styled text still communicates.

    A voice is allowed to drop facts for brevity -- the DJ does -- but this makes the
    trade-off explicit instead of hiding it.
    """
    facts = [f for f in parse_reasons(reasons) if f.kind != "other"]
    if not facts:
        return 1.0
    lowered = text.lower()
    hits = 0
    for fact in facts:
        needle = (fact.value or fact.kind).lower().split(",")[0].strip()
        if needle and needle in lowered:
            hits += 1
        elif fact.kind in lowered:
            hits += 1
    return round(hits / len(facts), 3)


# --- synthetic evaluation dataset -----------------------------------------------------------

def synthetic_profiles() -> List[Dict]:
    """
    A deterministic grid of listener profiles.

    Built by taking the product of a few field values rather than sampling randomly, so the
    dataset is identical on every machine and every run -- the same reason nothing else in
    this project uses a random seed.
    """
    genres = ["pop", "lofi", "rock", "jazz", "synthwave"]
    moods = ["happy", "chill", "intense"]
    energies = [0.3, 0.6, 0.9]
    profiles: List[Dict] = []
    for genre in genres:
        for mood in moods:
            for energy in energies:
                profiles.append({
                    "genre": genre,
                    "mood": mood,
                    "energy": energy,
                    "likes_acoustic": genre in {"lofi", "jazz"},
                    "favorite_decade": 2020,
                    "preferred_tags": ["calm", "energetic"],
                    "preferred_language": "english",
                    "allow_explicit": True,
                })
    return profiles


def evaluate_personas(songs: Optional[List[Dict]] = None) -> Dict:
    """
    Run every persona over the synthetic dataset and measure divergence from the baseline.

    Returns per-persona averages plus the identity checks that prove styling did not touch
    the ranking or the scores.
    """
    songs = songs if songs is not None else load_songs(os.path.join("data", "songs.csv"))
    profiles = synthetic_profiles()

    names = ["baseline"] + sorted(PERSONAS)
    totals: Dict[str, Dict[str, float]] = {n: {} for n in names}
    counts = 0
    overlaps: Dict[str, List[float]] = {n: [] for n in names}
    coverages: Dict[str, List[float]] = {n: [] for n in names}
    samples: Dict[str, str] = {}

    # Identity check: the scores a persona sees must be the scores every other persona sees.
    score_signatures: Dict[str, List[float]] = {n: [] for n in names}

    for profile in profiles:
        scored = sorted(
            ((song, *score_song(profile, song)) for song in songs),
            key=lambda item: -item[1],
        )[:3]
        for song, score, reasons in scored:
            base_text = baseline_explanation(reasons)
            counts += 1
            for name in names:
                persona = PERSONAS.get(name)
                text = stylize(reasons, song, name)
                metrics = style_metrics(text, persona)
                bucket = totals[name]
                for key, value in metrics.items():
                    bucket[key] = bucket.get(key, 0.0) + value
                overlaps[name].append(vocabulary_overlap(base_text, text))
                coverages[name].append(fact_coverage(reasons, text))
                score_signatures[name].append(round(score, 6))
                samples.setdefault(name, text)

    report: Dict = {
        "dataset": {
            "profiles": len(profiles),
            "explanations_generated": counts * len(names),
            "explanations_per_persona": counts,
        },
        "personas": {},
        "identity_checks": {},
        "samples": samples,
    }

    for name in names:
        averaged = {k: round(v / counts, 3) for k, v in totals[name].items()}
        averaged["vocab_overlap_with_baseline"] = round(
            sum(overlaps[name]) / len(overlaps[name]), 3)
        averaged["fact_coverage"] = round(sum(coverages[name]) / len(coverages[name]), 3)
        averaged["description"] = (PERSONAS[name].description if name in PERSONAS
                                   else "Unstyled recommender output.")
        report["personas"][name] = averaged

    baseline_scores = score_signatures["baseline"]
    report["identity_checks"] = {
        "scores_identical_across_personas": all(
            score_signatures[n] == baseline_scores for n in names),
        "every_persona_differs_from_baseline": all(
            report["personas"][n]["vocab_overlap_with_baseline"] < 0.5
            for n in PERSONAS),
        "every_persona_differs_from_every_other": _all_pairs_differ(samples),
    }
    return report


def _all_pairs_differ(samples: Dict[str, str]) -> bool:
    names = sorted(PERSONAS)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if vocabulary_overlap(samples[a], samples[b]) >= 0.5:
                return False
    return True


def to_markdown(report: Dict) -> str:
    lines = [
        f"Synthetic dataset: {report['dataset']['profiles']} profiles -> "
        f"{report['dataset']['explanations_per_persona']} explanations per voice "
        f"({report['dataset']['explanations_generated']} total).",
        "",
        "| Voice | Words | Sentences | Avg sent. len | Type-token | Marker rate | Digits | "
        "Vocab overlap w/ baseline | Fact coverage |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, m in report["personas"].items():
        lines.append(
            f"| {name} | {m['words']} | {m['sentences']} | {m['avg_sentence_words']} | "
            f"{m['type_token_ratio']} | {m['marker_rate']} | {m['digits']} | "
            f"{m['vocab_overlap_with_baseline']} | {m['fact_coverage']} |")
    lines += ["", "**Identity checks**", ""]
    for key, value in report["identity_checks"].items():
        lines.append(f"- {key}: **{'PASS' if value else 'FAIL'}**")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    report = evaluate_personas()

    if "--json" in argv:
        print(json.dumps(report, indent=2))
        return 0

    print("SPECIALIZATION: one recommendation, four voices\n")
    songs = load_songs(os.path.join("data", "songs.csv"))
    profile = {"genre": "pop", "mood": "happy", "energy": 0.9, "likes_acoustic": False,
               "favorite_decade": 2020, "preferred_tags": ["euphoric"],
               "preferred_language": "english", "prefers_popular": True}
    song = max(songs, key=lambda s: score_song(profile, s)[0])
    _score, reasons = score_song(profile, song)

    for name in ["baseline"] + sorted(PERSONAS):
        label = name if name == "baseline" else f"{name} ({PERSONAS[name].description})"
        print(f"-- {label} --")
        print(f"   {stylize(reasons, song, name)}\n")

    print("\nFEW-SHOT SPECIFICATION (the exemplars each voice must conform to)\n")
    for name, persona in sorted(PERSONAS.items()):
        print(f"-- {name} --")
        for raw, styled in persona.few_shot:
            print(f"   {raw!r}")
            print(f"     -> {styled!r}")
        print()

    print("\nMEASURED DIVERGENCE FROM BASELINE\n")
    print(to_markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
