---
name: stemsep
description: Split audio into stems with the stemsep CLI - a song into vocals / instrumental or bass / drums / vocals / other (and guitar / piano), a film or TV mix into speech / music / sfx (5.1 centre taken losslessly), or repair a stem you already have (denoise, dereverb, crowd removal, Apollo). Every run prints a null test showing how far the stems sum back to the source. Use whenever a task needs one part of a mix on its own. Triggers - "separate the vocals", "acapella", "instrumental", "karaoke track", "stems", "isolate the drums", "remove the music", "get the dialogue", "remove background noise", "dereverb", "split this audio".
allowed-tools: Bash(stemsep:*)
---

# stemsep: stems with a low-distortion discipline

`stemsep` wraps MSST (Music-Source-Separation-Training). If it isn't on PATH, it's the `stemsep`
script at the root of this repo (`stemsep.cmd` on Windows; install: `README.md`). An NVIDIA GPU makes it
fast; without one it uses Apple's GPU on a Mac, else the CPU (much slower). **Read
`README.md` before the first call:** it has the model table, every flag and the gotchas.

## 1. Pick the family: the one mistake that matters

Music models and cinema models are trained on different tasks and are **not interchangeable**.

| Source | Command | Gives |
|---|---|---|
| A song (stereo, usually 44.1k) | `stemsep music <file>` | `-s 2` vocals / instrumental, `-s 4` bass / drums / vocals / other, `-s 6` adds guitar and piano |
| A film, TV, trailer or game mix (5.1 or 48k) | `stemsep cinema <file>` | speech / music / sfx; on 5.1 also `dialogue_centre` straight off the centre channel |
| A stem you already have | `stemsep repair <file> -m denoise\|dereverb\|crowd\|apollo` | fixes artifacts; **don't** re-separate a stem |
| Not sure what the file is | `stemsep info <file>` | probes it and says which command fits |

- `music` on a film mix smears dialogue and effects into "other".
- `cinema` on a song gives three stems that mean nothing musically.

## 2. Run it

```bash
stemsep music  song.wav -s 2 -q best -o stems/     # best = two models ensembled, 2-3x slower
stemsep cinema movie.mkv --submix -o stems/        # also splits the music stem into 4
stemsep repair stems/speech_bed.wav -m dereverb
```

- **Output:** `<input>.stems/` next to the source unless `-o`. 24-bit WAV at the **source**
  sample rate. Point `-o` at a scratch folder when the input's folder isn't yours to write into.
- **Quality:** `-q fast|good|best`. `best` adds about +0.3–0.5 dB for 2–3× the time.
- **Languages:** `cinema --lang eng|deu|fra|spa|cmn|fao` picks Bandit v2's language-specific
  weights.
- **Models:** they download on first use (300 MB – 1.1 GB each). `stemsep models` lists them and
  marks what's cached; `stemsep models --pull NAME` fetches ahead.

## 3. Check the result before using it

- **Read the null test it prints.** It's how far the stems miss summing back to the source.
  - about `-147 dB`: an exact decomposition;
  - about `-20 dB`: the model threw signal away. On a `repair` pass that can be the point (it
    removed a lot), so listen to `removed.wav` before trusting it.
- **Listen for bleed**, not the leaderboard SDR. For re-balancing a mix, fullness matters more
  than zero bleed: bleed can be ducked, missing harmonics can't be put back.
- **On 5.1 the final dialogue is `dialogue_centre` plus `speech_bed`** if dialogue leaked into the
  surrounds. Check the bed before assuming it didn't.

## Rules

- **Never ensemble stems that mean different things.** `sw` (6-stem) carves guitar and piano
  out of `other`; a 4-stem model leaves them in. Averaging the two `other` stems would
  half-attenuate every guitar.
- **`repair -m apollo` goes last.** It repairs codec and separation artifacts.
- **`cinema --model bandit-plus` fails on the pinned install:** MSST's bandit code needs
  `asteroid`, which isn't installed. Use the default `bandit-v2`.
- **Words in a separated stem are not proof of speech.** Speech recognisers transcribe plenty of
  non-speech. Check with your ears or a sound-event tagger.
- **Related tools:**
  - text from the dialogue: [hear](https://github.com/badwolf-ro/hear)
    (`hear transcribe --isolate` runs `stemsep cinema` itself);
  - lyrics timed to a separated vocal: [songmap](https://github.com/badwolf-ro/songmap).
