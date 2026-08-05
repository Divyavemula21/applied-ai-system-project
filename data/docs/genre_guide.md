# Genre Guide

One section per genre in the catalog. Two jobs: give the retriever vocabulary that maps everyday
requests ("something for the gym", "background music for work") onto genre names, and give the
agent an `adjacent` list so it can widen a search when a genre is too thin to fill a playlist.

The `adjacent` field is the important structured bit. `data/songs.csv` has no notion of two genres
being similar — genre matching there is exact or nothing. This file is where that knowledge lives.

These descriptions are synthetic, written for this invented catalog with AI assistance.

## pop
- genre: pop
- adjacent: indie pop, edm
- typical_energy: 0.75-0.95
- typical_moods: happy, intense

Mainstream, hook-first songwriting with clean production and a chorus that arrives fast. Broad
appeal by design, which makes it the safe default when a listener has not said much about their
taste. Energy runs high. Good for commutes, workouts, getting ready, and anything that needs
momentum without demanding attention.

## indie pop
- genre: indie pop
- adjacent: pop, acoustic
- typical_energy: 0.65-0.80
- typical_moods: happy

Pop structure with rougher edges — guitars instead of synths, a live-band feel, a bit more
scruffiness in the mix. Sits between mainstream pop and acoustic music, so it is the natural
bridge for a listener who finds pop too polished and acoustic too quiet. Upbeat and celebratory
without going full dance.

## edm
- genre: edm
- adjacent: pop, synthwave
- typical_energy: 0.88-0.98
- typical_moods: happy, intense

Electronic dance music built around builds and drops. The highest-energy genre in the catalog.
Made for parties, festivals, dancing, and high-intensity exercise. A bad fit for studying,
sleeping, background listening, or any shared space where conversation matters.

## rock
- genre: rock
- adjacent: indie pop, pop
- typical_energy: 0.85-0.95
- typical_moods: intense

Loud guitars, live drums, and aggression as a feature. High energy and emotionally direct — good
for workouts, driving, and burning off a bad mood. Both rock tracks in this catalog carry explicit
lyrics, which matters for anyone filtering for clean content: excluding explicit songs effectively
removes rock from their options entirely.

## lofi
- genre: lofi
- adjacent: ambient, jazz, acoustic
- typical_energy: 0.35-0.45
- typical_moods: chill, focused

Low-fidelity instrumental loops — tape hiss, soft drums, repeating piano or guitar figures. Built
to be background music, so it is the standard answer for studying, deep work, reading, and winding
down. Low energy and almost always instrumental. The best-represented genre here, which means lofi
listeners get the deepest and most varied results.

## ambient
- genre: ambient
- adjacent: lofi, jazz
- typical_energy: 0.25-0.35
- typical_moods: chill

Textural music with no beat: slow pads, long swells, no percussion. Lower and calmer than lofi and
even more willing to vanish into the background. The right pick for meditation, sleep, anxiety,
and silence-adjacent focus. Only one ambient track exists in this catalog, so an ambient-first
listener will get a thin list and a correspondingly low confidence score.

## jazz
- genre: jazz
- adjacent: lofi, acoustic, ambient
- typical_energy: 0.35-0.50
- typical_moods: relaxed, moody

Acoustic instruments, brushed drums, walking bass, and a lot of deliberate space. Warm and
conversational at the relaxed end, melancholy and dim at the moody end. Suits cooking, dinner,
reading, cafés, and late evenings. Low-to-mid energy and instrumental, which makes it a reasonable
substitute when a lofi listener has run out of lofi.

## acoustic
- genre: acoustic
- adjacent: indie pop, jazz, lofi
- typical_energy: 0.30-0.55
- typical_moods: relaxed, happy

Guitars, voices, and audible rooms — organic, unprocessed, human-scale. Spans genuinely quiet
(fingerpicked and gentle) to mid-tempo and sunny. The clearest answer for anyone who asks for
"real instruments" or "nothing electronic". Relaxing without being sleepy at the low end, warm and
uplifting at the top.

## synthwave
- genre: synthwave
- adjacent: edm, pop
- typical_energy: 0.70-0.80
- typical_moods: moody, nostalgic

Retro-futurist synth music: gated drums, analogue basslines, 1980s soundtrack melancholy. Moody
and nostalgic rather than happy, and mid-to-high energy, so it works as atmospheric focus music for
people who find ambient too passive. Only one synthwave track exists here, so this is the thinnest
genre in the catalog and the clearest example of a niche taste getting a weak result.
