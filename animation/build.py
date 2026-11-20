"""Build narration, subtitles, and Manim renders for the ALOPEX paper tour."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
NARRATION_FILE = ROOT / "narration.json"
GENERATED = ROOT / "generated"
VOICE_DIR = GENERATED / "voice"
MANIFEST_FILE = GENERATED / "narration_manifest.json"
DIST = ROOT / "dist"
SCRIPT_OUTPUT = DIST / "voiceover_script.md"
SRT_OUTPUT = DIST / "alopex_1994_paper_tour.srt"
VOICE = "en-US-AriaNeural"
VOICE_RATE = "-5%"
SRT_BLOCK = re.compile(
    r"(?P<index>\d+)\s*\n"
    r"(?P<start>\d{2}:\d{2}:\d{2},\d{3})\s+-->\s+"
    r"(?P<end>\d{2}:\d{2}:\d{2},\d{3})\s*\n"
    r"(?P<text>.*?)(?=\n{2,}|\Z)",
    re.DOTALL,
)


@dataclass(frozen=True)
class Quality:
    name: str
    resolution: str
    frame_rate: int
    crf: int


QUALITIES = {
    "preview": Quality("preview", "854,480", 15, 25),
    "final": Quality("final", "1920,1080", 30, 18),
}


def run(command: list[str], *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    """Run a subprocess with readable logging and strict error handling."""

    print("+", " ".join(command), flush=True)
    return subprocess.run(
        command,
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=capture,
    )


def load_beats() -> list[dict[str, str]]:
    beats = json.loads(NARRATION_FILE.read_text(encoding="utf-8"))
    required = {"id", "section", "text"}
    if not isinstance(beats, list) or not beats:
        raise ValueError("narration.json must contain a non-empty list")
    ids: set[str] = set()
    for beat in beats:
        if not isinstance(beat, dict) or not required.issubset(beat):
            raise ValueError(f"invalid narration beat: {beat!r}")
        if beat["id"] in ids:
            raise ValueError(f"duplicate narration id: {beat['id']}")
        ids.add(beat["id"])
    return beats


def content_hash(beat: dict[str, str]) -> str:
    payload = json.dumps(
        {"voice": VOICE, "rate": VOICE_RATE, "text": beat["text"]},
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def audio_duration(path: Path) -> float:
    result = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture=True,
    )
    return float(result.stdout.strip())


def synthesize(beats: list[dict[str, str]], *, skip_tts: bool) -> list[dict[str, Any]]:
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    timeline = 0.0

    for beat in beats:
        audio = VOICE_DIR / f"{beat['id']}.mp3"
        subtitles = VOICE_DIR / f"{beat['id']}.srt"
        stamp = VOICE_DIR / f"{beat['id']}.sha256"
        expected_hash = content_hash(beat)
        cached = (
            audio.exists()
            and subtitles.exists()
            and stamp.exists()
            and stamp.read_text(encoding="utf-8").strip() == expected_hash
        )
        if not cached:
            if skip_tts:
                raise FileNotFoundError(f"voice cache is missing or stale for {beat['id']}")
            run(
                [
                    sys.executable,
                    "-m",
                    "edge_tts",
                    "--voice",
                    VOICE,
                    f"--rate={VOICE_RATE}",
                    "--text",
                    beat["text"],
                    "--write-media",
                    str(audio),
                    "--write-subtitles",
                    str(subtitles),
                ]
            )
            stamp.write_text(expected_hash + "\n", encoding="utf-8")

        duration = audio_duration(audio)
        entry = {
            **beat,
            "audio": str(audio.relative_to(ROOT)),
            "subtitles": str(subtitles.relative_to(ROOT)),
            "duration": duration,
            "start": timeline,
            "end": timeline + duration,
        }
        manifest.append(entry)
        timeline += duration

    MANIFEST_FILE.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def timestamp_to_ms(value: str) -> int:
    hours, minutes, remainder = value.split(":")
    seconds, millis = remainder.split(",")
    return ((int(hours) * 60 + int(minutes)) * 60 + int(seconds)) * 1000 + int(millis)


def ms_to_timestamp(value: int) -> str:
    hours, remainder = divmod(value, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def split_caption_cue(
    start: int, end: int, cue_text: str, *, max_chars: int = 84
) -> list[tuple[int, int, str]]:
    """Split a long TTS phrase into readable, proportionally timed cues."""
    if len(cue_text) <= max_chars:
        return [(start, end, cue_text)]

    words = cue_text.split()
    chunks: list[str] = []
    active: list[str] = []
    for word in words:
        candidate = " ".join([*active, word])
        if active and len(candidate) > max_chars:
            chunks.append(" ".join(active))
            active = [word]
        else:
            active.append(word)
    if active:
        chunks.append(" ".join(active))

    # Greedy wrapping can leave a single short word at the end.  Rebalance
    # adjacent chunks without ever exceeding the requested maximum.
    for index in range(len(chunks) - 1, 0, -1):
        while len(chunks[index]) < max_chars * 0.4:
            previous_words = chunks[index - 1].split()
            if len(previous_words) <= 1:
                break
            moved = previous_words.pop()
            candidate = f"{moved} {chunks[index]}"
            if len(candidate) > max_chars:
                break
            chunks[index - 1] = " ".join(previous_words)
            chunks[index] = candidate
    # Spoken time tracks characters closely enough for subtitle subdivision;
    # assigning boundaries cumulatively also preserves the source cue exactly.
    weights = [max(1, len(chunk)) for chunk in chunks]
    total_weight = sum(weights)
    duration = max(len(chunks), end - start)
    result: list[tuple[int, int, str]] = []
    elapsed_weight = 0
    for index, (chunk, weight) in enumerate(zip(chunks, weights)):
        chunk_start = start + round(duration * elapsed_weight / total_weight)
        elapsed_weight += weight
        chunk_end = end if index == len(chunks) - 1 else start + round(
            duration * elapsed_weight / total_weight
        )
        result.append((chunk_start, max(chunk_start + 1, chunk_end), chunk))
    return result


def merge_subtitles(manifest: list[dict[str, Any]]) -> None:
    cues: list[tuple[int, int, str]] = []
    for beat in manifest:
        offset = round(float(beat["start"]) * 1000)
        source = ROOT / beat["subtitles"]
        text = source.read_text(encoding="utf-8-sig").replace("\r\n", "\n").strip()
        matches = list(SRT_BLOCK.finditer(text))
        if not matches:
            # Edge TTS normally emits timed phrases; retain an accessible fallback.
            cues.append((offset, offset + round(float(beat["duration"]) * 1000), beat["text"]))
            continue
        for match in matches:
            cues.extend(
                split_caption_cue(
                    offset + timestamp_to_ms(match.group("start")),
                    offset + timestamp_to_ms(match.group("end")),
                    " ".join(match.group("text").split()),
                )
            )

    # Edge's phrase boundaries can overlap by a few milliseconds. Clamp each
    # cue to the next start so burned-in subtitles never stack briefly.
    normalized: list[tuple[int, int, str]] = []
    for index, (start, end, cue_text) in enumerate(cues):
        if index + 1 < len(cues):
            end = min(end, cues[index + 1][0])
        normalized.append((start, max(start + 1, end), cue_text))

    rendered = []
    for index, (start, end, cue_text) in enumerate(normalized, 1):
        rendered.append(
            f"{index}\n{ms_to_timestamp(start)} --> {ms_to_timestamp(end)}\n{cue_text}\n"
        )
    DIST.mkdir(parents=True, exist_ok=True)
    SRT_OUTPUT.write_text("\n".join(rendered), encoding="utf-8")


def export_script(beats: list[dict[str, str]]) -> None:
    lines = [
        "# Voiceover Script — ALOPEX (1994)",
        "",
        f"Synthetic voice: `{VOICE}` at `{VOICE_RATE}` rate.",
        "",
    ]
    active_section = None
    for beat in beats:
        if beat["section"] != active_section:
            active_section = beat["section"]
            lines.extend([f"## {active_section}", ""])
        lines.extend([f"### {beat['id']}", "", beat["text"], ""])
    DIST.mkdir(parents=True, exist_ok=True)
    SCRIPT_OUTPUT.write_text("\n".join(lines), encoding="utf-8")


def require_render_dependencies() -> None:
    missing_commands = [name for name in ("ffmpeg", "ffprobe", "latex", "dvisvgm") if not shutil.which(name)]
    if missing_commands:
        raise RuntimeError(
            "Missing render commands: "
            + ", ".join(missing_commands)
            + ". See animation/README.md for the apt prerequisites."
        )


def find_raw_render(stem: str) -> Path:
    matches = sorted(
        (path for path in (ROOT / "media").rglob(f"{stem}.mp4") if path.is_file()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not matches:
        raise FileNotFoundError(f"Manim did not produce {stem}.mp4")
    return matches[0]


def render(quality: Quality) -> Path:
    require_render_dependencies()
    raw_stem = f"alopex_1994_paper_tour_{quality.name}_raw"
    run(
        [
            sys.executable,
            "-m",
            "manim",
            "render",
            "--disable_caching",
            "--resolution",
            quality.resolution,
            "--frame_rate",
            str(quality.frame_rate),
            "--output_file",
            raw_stem,
            "alopex_paper.py",
            "AlopexPaperTour",
        ]
    )
    return find_raw_render(raw_stem)


def burn_captions(raw_video: Path, quality: Quality) -> Path:
    output_name = (
        "alopex_1994_paper_tour.mp4"
        if quality.name == "final"
        else "alopex_1994_paper_tour_preview.mp4"
    )
    output = DIST / output_name
    subtitle_filter = (
        f"subtitles={SRT_OUTPUT}:"
        "force_style='FontName=DejaVu Sans,FontSize=14,PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&HCC000000,BorderStyle=3,Outline=1,Shadow=0,MarginV=28,Alignment=2'"
    )
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_video),
            "-vf",
            subtitle_filter,
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            str(quality.crf),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output),
        ]
    )
    return output


def verify_video(path: Path, quality: Quality, expected_duration: float) -> None:
    result = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,r_frame_rate",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture=True,
    )
    metadata = json.loads(result.stdout)
    streams = metadata["streams"]
    video = next(stream for stream in streams if stream["codec_type"] == "video")
    audio = next(stream for stream in streams if stream["codec_type"] == "audio")
    width, height = (int(value) for value in quality.resolution.split(","))
    duration = float(metadata["format"]["duration"])
    numerator, denominator = (int(value) for value in video["r_frame_rate"].split("/"))
    frame_rate = numerator / denominator
    assert video["codec_name"] == "h264"
    assert audio["codec_name"] == "aac"
    assert (video["width"], video["height"]) == (width, height)
    assert abs(frame_rate - quality.frame_rate) < 0.01
    assert abs(duration - expected_duration) < 2.0
    if quality.name == "final":
        assert 8 * 60 <= duration <= 12 * 60, f"final duration {duration:.1f}s is outside 8–12 minutes"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality", choices=QUALITIES, default="preview")
    parser.add_argument("--skip-tts", action="store_true", help="require and reuse the existing voice cache")
    parser.add_argument("--assets-only", action="store_true", help="generate narration, subtitles, and script without rendering")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    beats = load_beats()
    export_script(beats)
    manifest = synthesize(beats, skip_tts=args.skip_tts)
    merge_subtitles(manifest)
    duration = float(manifest[-1]["end"])
    print(f"Narration: {len(beats)} beats, {duration / 60:.2f} minutes")
    if args.assets_only:
        return
    quality = QUALITIES[args.quality]
    raw = render(quality)
    output = burn_captions(raw, quality)
    verify_video(output, quality, duration)
    print(f"Built {output}")


if __name__ == "__main__":
    main()
