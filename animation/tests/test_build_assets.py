from __future__ import annotations

import json
from pathlib import Path

import pytest

from build import load_beats, ms_to_timestamp, split_caption_cue, timestamp_to_ms


ROOT = Path(__file__).resolve().parents[1]


def test_narration_ids_are_unique_and_sections_are_ordered() -> None:
    beats = load_beats()
    ids = [beat["id"] for beat in beats]
    assert len(ids) == len(set(ids))
    assert ids[0] == "opening_title"
    assert ids[-1] == "closing_credits"
    assert len(beats) >= 30


def test_narration_is_research_length() -> None:
    beats = json.loads((ROOT / "narration.json").read_text(encoding="utf-8"))
    word_count = sum(len(beat["text"].split()) for beat in beats)
    assert 1_200 <= word_count <= 1_800


@pytest.mark.parametrize(
    ("stamp", "milliseconds"),
    [
        ("00:00:00,000", 0),
        ("00:01:02,345", 62_345),
        ("01:02:03,004", 3_723_004),
    ],
)
def test_srt_timestamp_round_trip(stamp: str, milliseconds: int) -> None:
    assert timestamp_to_ms(stamp) == milliseconds
    assert ms_to_timestamp(milliseconds) == stamp


def test_long_caption_cues_are_split_without_losing_text_or_time() -> None:
    source = " ".join(["correlation"] * 30)
    cues = split_caption_cue(1_000, 11_000, source, max_chars=40)
    assert len(cues) > 1
    assert " ".join(cue[2] for cue in cues) == source
    assert cues[0][0] == 1_000
    assert cues[-1][1] == 11_000
    assert all(len(cue[2]) <= 40 for cue in cues)
    assert all(left[1] == right[0] for left, right in zip(cues, cues[1:]))
