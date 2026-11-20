# ALOPEX 1994 Manim Animation

This isolated Python 3.11 project renders a narrated, captioned tour of:

> K. P. Unnikrishnan and K. P. Venugopal (1994), “Alopex: A
> Correlation-Based Learning Algorithm for Feed-Forward and Recurrent Neural
> Networks,” *Neural Computation* 6(3), 469–490.

The scientific source is `../reference/alopex-94.pdf`. The animation covers
the original Boltzmann/temperature rule only. It deliberately excludes later
ALOPEX-B, BIA, LPS, and 2026 research variants.

## System prerequisites

On this Ubuntu host, Manim needs Cairo/Pango headers and LaTeX. These packages
require the local user's sudo password:

```bash
sudo apt update
sudo apt install libcairo2-dev libpango1.0-dev texlive-latex-base texlive-latex-extra texlive-fonts-recommended dvisvgm
```

FFmpeg, Python 3.11 development headers, a C compiler, and `pkg-config` are
already installed.

## Build

From this directory:

```bash
uv sync
uv run python build.py --quality preview
uv run python build.py --quality final
```

The first build synthesizes the 33 narration beats with the
`en-US-AriaNeural` voice and caches them in `generated/voice/`. It requires an
internet connection. Later builds may require the cache explicitly:

```bash
uv run python build.py --quality preview --skip-tts
```

To prepare only audio, subtitles, timing data, and the Markdown script:

```bash
uv run python build.py --assets-only
```

Outputs are written to `dist/`:

- `alopex_1994_paper_tour.mp4` — 1920×1080, 30 fps, narrated and captioned.
- `alopex_1994_paper_tour_preview.mp4` — low-resolution review render.
- `alopex_1994_paper_tour.srt` — reusable subtitles.
- `voiceover_script.md` — the canonical narration in human-readable form.

The final MP4 is verified with `ffprobe` for H.264 video, AAC audio, exact
resolution, and an 8–12 minute duration.

## Project structure

- `alopex_sim.py` implements equations (3), (4), (6c), and (7)–(9) as a pure,
  deterministic NumPy simulator.
- `narration.json` is the single source for narration text and beat order.
- `build.py` synthesizes voice, merges subtitle timings, invokes Manim, burns
  captions with FFmpeg, and validates the media artifact.
- `alopex_paper.py` contains the complete `AlopexPaperTour` Manim scene.
- `tests/` checks the original update equations, annealing schedule,
  determinism, narration length, and subtitle timestamp logic.

## Tests

```bash
uv run pytest
```

The plotted two-dimensional ALOPEX trajectory is a seeded illustration and is
labelled accordingly. Tables and historical numerical claims are separately
labelled as paper-reported results.

## Status & maintenance checklist (November 2026)

- [x] Deterministic 1994 Boltzmann-rule simulator (`alopex_sim.py`), narration beats (`narration.json`), and unit tests complete.
- [ ] Keep this project strictly scoped to the historical 1994 rule—do not mix 2026 activation-space, learned-credit, or `alopex-u` claims into the narration.
- [ ] Run `uv run pytest` and `uv run python build.py --quality preview --skip-tts` before regenerating `dist/` MP4/SRT exports.
