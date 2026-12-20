import json
from dataclasses import replace

import pytest

from jimbomind.recovery import CURSOR, SOURCE, Drill, Group, Limits, audit_source

S = 4_000_000_000
PROBE = Group(S, (7, 8, 9), Limits(3, (0,), 10), Limits(4, (131072, 65536), 10))


def test_pair_isolation_and_reservation(tmp_path):
    assert PROBE.end == S + 461824
    other = replace(PROBE, start=PROBE.end, streams=(10, 11, 12))
    for bad in (replace(other, start=CURSOR), replace(other, start=PROBE.end - 1),
                replace(other, streams=(10, 8, 12)), replace(other, streams=(10, 11, 11))):
        with pytest.raises(ValueError):
            Drill(tmp_path / "bad", {"probe": PROBE, "screen": bad})
    assert not (tmp_path / "bad").exists()
    groups = {name: replace(PROBE, start=S + i * 461824, streams=(3*i, 3*i+1, 3*i+2))
              for i, name in enumerate(("probe", "screen", "validation1", "validation2", "validation3"))}
    drill = Drill(tmp_path / "all", groups)
    for name, group in groups.items():
        for arm in ("control", "candidate"):
            first = drill.run(name, arm, mirror=SOURCE, updates=1, quote=1, charge=1)
            assert (first["start"], first["stream"]) == (group.start, group.streams[0])


def test_exact_and_repeated_rewind_are_arm_local(tmp_path):
    drill = Drill(tmp_path / "pair", {"probe": PROBE})
    left = drill.run("probe", "control", mirror=SOURCE, updates=3, completed=2, quote=4, charge=3)
    a, b = left["saves"]
    assert (left["next_seed"], left["start"]) == (1310724096, S)
    assert (a["update"], a["steps"], a["next_seed"]) == (20001, 1310785536, S + 66560)
    assert b["next_seed"] == S + 132096
    exact = drill.run("probe", "control", mirror=b["sha256"], updates=1, quote=3, charge=3)
    assert (exact["start"], exact["stream"]) == (S + 132096, 8)
    untouched = drill.report("probe", "control")
    assert untouched["void"] == []

    arm = ("probe", "candidate")
    failed = drill.run(*arm, mirror=SOURCE, updates=3, completed=2, disconnect=True, quote=4, charge=4)
    mirror = failed["saves"][0]["sha256"]
    retry = drill.run(*arm, mirror=mirror, updates=1, disconnect=True, quote=2, charge=2)
    assert retry["start"] == S + 197632
    last = drill.run(*arm, mirror=mirror, updates=3, quote=4, charge=4)
    assert (last["start"], last["upper"], last["stream"]) == (S + 264192, PROBE.end, 9)
    book = drill.report(*arm)
    assert book["void"] == [[S + 66560, S + 264192]]
    assert book["spent"] == 10
    assert [(r["update"], r["segment"]) for r in book["effective"]] == [
        (20001, 0), (20002, 2), (20003, 2), (20004, 2)]
    assert [s["used"] for s in book["segments"]] == [
        [S, S + 132096], [S + 197632, S + 264192], [S + 264192, PROBE.end]]
    assert drill.report("probe", "control") == untouched


def test_disconnect_before_first_save_never_remaps_to_start(tmp_path):
    drill = Drill(tmp_path / "pair", {"probe": PROBE})
    arm = ("probe", "candidate")
    drill.run(*arm, mirror=SOURCE, updates=2, completed=0, disconnect=True, quote=4, charge=3)
    next_run = drill.run(*arm, mirror=SOURCE, updates=2, quote=4, charge=2)
    assert next_run["start"] == S + 132096
    assert next_run["saves"][0]["update"] == 20001


@pytest.mark.parametrize("failure", ["upper", "loss", "budget", "updates", "hash", "restart"])
def test_refuse_before_consumption(tmp_path, failure):
    directory = tmp_path / "pair"
    drill = Drill(directory, {"probe": PROBE})
    arm = ("probe", "control")
    first = drill.run(*arm, mirror=SOURCE, updates=2, quote=7, charge=7)
    ck = first["saves"][1]
    if failure == "upper":
        path = directory / "probe-control.json"
        book = json.loads(path.read_text())
        del book["segments"][0]["upper"]
        path.write_text(json.dumps(book))
    elif failure == "hash":
        (directory / ck["file"]).write_text("wrong mirror")
    elif failure == "restart":
        drill.run(*arm, mirror=ck["sha256"], updates=1, quote=1, charge=1)
    before = {p: p.read_bytes() for p in directory.iterdir()}
    with pytest.raises(ValueError):
        drill.run(*arm, mirror=SOURCE if failure == "loss" else ck["sha256"],
                  updates=2 if failure == "updates" else 1, quote=4 if failure == "budget" else 2, charge=1)
    assert {p: p.read_bytes() for p in directory.iterdir()} == before


def test_only_pinned_bytes_can_reach_deserialization(tmp_path):
    weights = tmp_path / "averaged.pt"
    weights.write_bytes(b"model only")
    with pytest.raises(ValueError, match="full final checkpoint"):
        audit_source(weights, None, None)


def test_failed_segment_over_quote_is_settled_at_cost(tmp_path):
    directory = tmp_path / "pair"
    drill = Drill(directory, {"probe": PROBE})
    empty = dict(segments=[], effective=[], spent=0, void=[])
    assert drill.report("probe", "candidate") == empty
    arm = ("probe", "control")
    failed = drill.run(*arm, mirror=SOURCE, updates=1, quote=2, charge=3, disconnect=True)
    before = drill.report(*arm)
    assert before["spent"] == before["segments"][0]["charge"] == 3
    assert drill.report("probe", "candidate") == empty
    assert not (directory / "probe-candidate.json").exists()
    mirror = failed["saves"][0]["sha256"]
    with pytest.raises(ValueError, match="budget"):
        drill.run(*arm, mirror=mirror, updates=1, quote=8, charge=1)
    assert drill.report(*arm) == before
    drill.run(*arm, mirror=mirror, updates=1, quote=7, charge=7)
    assert drill.report(*arm)["spent"] == 10


def test_latest_save_alone_does_not_prove_exact_recovery(tmp_path):
    drill = Drill(tmp_path / "pair", {"probe": PROBE})
    arm = ("probe", "candidate")
    failed = drill.run(*arm, mirror=SOURCE, updates=3, completed=2, disconnect=True, quote=4, charge=3)
    retry = drill.run(*arm, mirror=failed["saves"][-1]["sha256"], updates=1, quote=2, charge=2)
    assert retry["start"] == S + 197632
    assert drill.report(*arm)["void"] == [[S + 132096, S + 197632]]


def test_first_save_failure_leaves_pre_use_receipt(tmp_path):
    directory = tmp_path / "pair"
    drill = Drill(directory, {"probe": PROBE})
    (directory / "probe-control-0-20001.json").mkdir()  # obstruct the first checkpoint
    request = dict(mirror=SOURCE, updates=2, quote=3, charge=2)
    with pytest.raises(OSError):
        drill.run("probe", "control", **request)
    path = directory / "probe-control.json"
    before = path.read_bytes()
    segment, = json.loads(before)["segments"]
    assert (segment["segment"], segment["sha256"], segment["update"], segment["next_seed"],
            segment["start"], segment["upper"], segment["stream"]) == (0, SOURCE, 20000, CURSOR, S, S + 132096, 7)
    assert "used" not in segment
    files = set(directory.iterdir())
    with pytest.raises(ValueError, match="unsettled"):
        drill.run("probe", "control", **request)
    assert path.read_bytes() == before
    assert set(directory.iterdir()) == files
