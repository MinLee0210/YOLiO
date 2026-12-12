from pathlib import Path

import pytest

from scripts.data.cache_clip_dataset import (
    LABEL_MAPS,
    _desed,
    _split_name,
    _urbansed,
)
from scripts.data.cache_longform_dataset import (
    REALDESED_MAP,
    REALDESED_ORDER,
    _realdesed,
)
from scripts.data.cache_as_strong import strong_events


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def test_desed_adapter_groups_annotations(tmp_path):
    audio = tmp_path / "audio" / "eval" / "public"
    _touch(audio / "abc_0_10.wav")
    meta = tmp_path / "metadata" / "eval" / "public.tsv"
    meta.parent.mkdir(parents=True)
    meta.write_text(
        "filename\tonset\toffset\tevent_label\n"
        "abc_0_10.wav\t1.0\t2.0\tDog\n"
        "abc_0_10.wav\t3.0\t4.0\tCat\n"
    )
    items = list(_desed(tmp_path))
    assert len(items) == 1
    clip, path, events = items[0]
    assert clip == "abc_0_10"
    assert path == audio / "abc_0_10.wav"
    assert events == [(1.0, 2.0, "Dog"), (3.0, 4.0, "Cat")]


def test_urbansed_adapter_reads_three_column_annotations(tmp_path):
    _touch(tmp_path / "audio" / "test" / "soundscape_test_0.wav")
    ann = tmp_path / "annotations" / "test" / "soundscape_test_0.txt"
    ann.parent.mkdir(parents=True)
    ann.write_text("1.0\t2.0\tdog_bark\n3.0\t4.0\tsiren\n")
    items = list(_urbansed(tmp_path, "test"))
    assert items[0][0] == "soundscape_test_0"
    assert items[0][2] == [(1.0, 2.0, "dog_bark"), (3.0, 4.0, "siren")]


def test_split_names_match_training_config():
    assert _split_name("desed", None) == "test"
    assert _split_name("urbansed", "validate") == "val"
    assert _split_name("urbansed", "test") == "test"
    with pytest.raises(ValueError):
        _split_name("urbansed", None)


def test_label_maps_are_one_to_one():
    for labels in LABEL_MAPS.values():
        assert len(labels) == len(set(labels.values()))
    assert set(REALDESED_MAP) == set(REALDESED_ORDER)
    assert len(REALDESED_MAP) == len(set(REALDESED_MAP.values()))


def test_realdesed_adapter_reads_metadata_and_annotations(tmp_path):
    split = tmp_path / "test"
    (split / "audio").mkdir(parents=True)
    (split / "audio" / "000001.wav").write_bytes(b"")
    (split / "metadata.csv").write_text("filename\n000001.wav\n")
    (split / "annotations.csv").write_text(
        "filename,onset,offset,class\n"
        "000001.wav,1.0,2.0,footsteps\n"
        "000001.wav,3.0,4.0,coffee_machine\n"
    )
    items = list(_realdesed(tmp_path, "test"))
    assert len(items) == 1
    clip, path, events = items[0]
    assert clip == "000001"
    assert path.name == "000001.wav"
    assert events == [(1.0, 2.0, "footsteps"), (3.0, 4.0, "coffee_machine")]


def test_strong_events_parser_handles_multiple_events_and_commas():
    raw = [
        "Class labels: Music (/m/04rlf)",
        "Strong events: (0.000s - 10.000s) Music (/m/04rlf) | "
        "(1.0s - 2.5s) Ice cream truck, ice cream van (/m/03cl9h)",
    ]
    assert strong_events(raw) == [
        (0.0, 10.0, "Music"),
        (1.0, 2.5, "Ice cream truck, ice cream van"),
    ]
    assert strong_events([]) == []


def test_custom_adapter_reads_mixer_layout(tmp_path):
    from scripts.data.cache_clip_dataset import _custom

    (tmp_path / "audio").mkdir()
    (tmp_path / "audio" / "mix_000000.wav").write_bytes(b"")
    (tmp_path / "events.tsv").write_text(
        "clip\tonset\toffset\tlabel\n"
        "mix_000000\t1.0\t2.0\tBouncing\n"
    )
    items = list(_custom(tmp_path, "train"))
    assert items[0][0] == "mix_000000"
    assert items[0][2] == [(1.0, 2.0, "Bouncing")]
