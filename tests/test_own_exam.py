"""What an exam claims, and which rounds an update learns from."""

import queue
import threading

import numpy as np
import pytest

pytest.importorskip("jimbomind_native")
torch = pytest.importorskip("torch")

from jimbomind.own import exam, net, odds, train  # noqa: E402


def test_few_games_leave_the_win_rate_in_doubt():
    """One game on every deck, eight of them won, does not show that more than half are won."""
    r = exam.report([1] * 8 + [0] * 7, 1)
    assert r["win"] == pytest.approx(8 / 15) and r["low"] < 0.4
    assert exam.report([1] * 15, 1)["low"] < 1
    assert exam.report([800] * 8 + [0] * 7, 800)["error"] < 0.002


def test_an_exam_keeps_off_the_games_trained_on(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["exam", "kept.pt", "--first", str(train.TRAIN_SEEDS - 10), "--games", "15"])
    with pytest.raises(SystemExit):
        exam.main()
    assert "--first" in capsys.readouterr().err


def test_a_checkpoint_goes_with_the_inputs_it_was_trained_on(tmp_path, monkeypatch):
    """The weights fit an engine that tells other things in as many numbers, too."""
    old, new = tmp_path / "old.pt", tmp_path / "new.pt"
    torch.save({"done": 1}, old)  # says nothing of its inputs, as own-agent-v1
    monkeypatch.setattr(net.J, "INPUTS", 2)
    net.save(new, net.Shape(), net.ENGINE, {"done": 2})
    kept = net.load(new, "cpu")
    assert kept["done"] == 2 and kept["engine"] == net.ENGINE
    with pytest.raises(ValueError, match="version 1 .* version 2"):
        net.load(old, "cpu")
    monkeypatch.setattr(net.J, "INPUTS", 1)
    assert net.load(old, "cpu")["done"] == 1
    with pytest.raises(ValueError, match="version 2 .* version 1"):
        net.load(new, "cpu")


def test_an_estimate_goes_with_the_inputs_it_was_learned_on(tmp_path, monkeypatch, trains):
    """Else a checkpoint begun with it would pass for one of the inputs at hand."""
    old, new, weights = tmp_path / "old.npz", tmp_path / "new.npz", np.arange(3, dtype=np.float32)
    np.savez(old, w=weights)  # from before estimates said so
    monkeypatch.setattr(net.J, "INPUTS", 1)
    assert (odds.load(old) == weights).all()
    monkeypatch.setattr(net.J, "INPUTS", 2)
    odds.save(new, weights)
    assert (odds.load(new) == weights).all()
    for program, option in ((train, "--odds"), (odds, "--start")):
        monkeypatch.setattr("sys.argv", ["", str(tmp_path / "out"), option, str(old)])
        with pytest.raises(ValueError, match="version 1 .* version 2"):
            program.main()


def test_a_player_ahead_of_the_others_waits_for_them():
    """Every update learns from the same round of all players, whichever is done first."""

    class Played(str):
        def to(self, device) -> "Played":
            return Played(f"{self} on {device}")

    rounds, early = queue.Queue(), [queue.Queue(), queue.Queue()]
    loader = threading.Thread(target=train.fetch, args=(rounds, early, "GPU"), daemon=True)
    loader.start()
    for which, turn in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        rounds.put((which, Played(f"{which}.{turn}"), [f"kept {which}.{turn}"], 10 * turn + which, 1.0))
    for turn in range(2):
        played, kept, begun, _ = train.next_round(early, loader.is_alive)
        assert list(played) == [f"{which}.{turn} on GPU" for which in range(2)]
        assert kept == [f"kept {which}.{turn}" for which in range(2)]
        assert begun == 10 * turn + 1
