"""Offline blind visits and decision histories. No model calls or access from the agent process."""
import gzip
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

from . import harness, panel, records, replay, versions, visible
from .judge import JUDGE_VERSION
from .lasthand import PLAY_ACTIONS
from .search import VERB_ACTIONS
from .simenv import EvalSettings

SKIP_BLIND, DISCARD = 3, 1
BLINDS = ("Small", "Big", "Boss")
OUTCOMES = ("failed", "later_loss", "won")


def _resources(state):
    return {"cash": state["dollars"], "jokers": len(state["jokers"]), "consumables": len(state["consumables"])}


def trace(rec, path):
    """Publish one matched game. Decision ranges are zero-based, half-open offsets into its gzip JSON lines."""
    visits, starts = [], []
    current = None
    step = 0
    tmp = path.with_suffix(".part")

    def observe(raw, legal, specs, action, passed):
        nonlocal current, step
        verb = action[0]
        if verb not in legal:
            raise ValueError(f"illegal recorded action at {step}")
        picks = {a: specs[i].tolist() for i, a in enumerate(VERB_ACTIONS) if a in legal}
        point = json.dumps({"step": step, "action": action, "legal": legal, "picks": picks})
        stream.write(point[:-1].encode() + b',"state":' + raw + b'}\n')
        state = visible.decode(raw)
        ante, blind = state["ante"], state["blind_on_deck"]
        if not starts or starts[-1][0] != ante:
            starts.append((ante, step, _resources(state)))
        # A forced blind selection (notably a Boss) never appears in the action log. Count the actual round,
        # not visits to the selection screen: a reorder or a Boss reroll can leave the player on that screen.
        if current is None and (verb == SKIP_BLIND or state["state"] == "SELECTING_HAND"):
            _, previous, opening = starts[max(0, len(starts) - 2)]
            current = {"ante": ante, "blind": blind, "boss": state["blind_choices"]["Boss"],
                       "previous_start": previous, "ante_start": starts[-1][1], "start": step,
                       "window_entry": opening, "entry": _resources(state), "plays": 0, "discards": 0}
        if current is not None:
            current["plays"] += verb in PLAY_ACTIONS
            current["discards"] += verb == DISCARD
            if verb == SKIP_BLIND or passed or step + 1 == rec["n_actions"]:
                outcome = "skipped" if verb == SKIP_BLIND else "failed" if not passed else (
                    "won" if rec["won"] else "later_loss")
                visits.append(dict(current, stop=step + 1, outcome=outcome))
                current = None
        elif passed:
            raise ValueError(f"unaccounted round at {step}")
        step += 1

    with gzip.open(tmp, "wb", compresslevel=1) as stream:
        result = replay.replay(rec, observe=observe)
    if not replay.matches(rec, result) or step != len(rec["actions"]):
        raise ValueError("replay mismatch")
    if not visits or (not rec["won"] and visits[-1]["outcome"] != "failed"):
        raise ValueError("ending outside a challenge")
    tmp.replace(path)
    return dict(result, deck=rec["opening"]["deck"], visits=visits)


def _row(deck, ante, blind, visits, openings):
    counts = Counter(v["outcome"] for v in visits)
    challenges = len(visits) - counts["skipped"]
    means = {}
    for outcome in OUTCOMES:
        group = [v for v in visits if v["outcome"] == outcome]
        if group:
            means[outcome] = {k: fmean(v[k] for v in group) for k in ("plays", "discards")}
            for point in ("window_entry", "entry"):
                means[outcome][point] = {k: fmean(v[point][k] for v in group) for k in group[0][point]}
    return {"deck": deck, "ante": ante, "blind": blind, "openings": openings, "reached": len(visits),
            "challenged": challenges, "skipped": counts["skipped"], **{k: counts[k] for k in OUTCOMES},
            "loss_share": counts["failed"] / openings,
            "failure_rate": counts["failed"] / challenges if challenges else None, "means": means}


def summarize(games):
    stages, bosses = defaultdict(list), defaultdict(list)
    decks = Counter(g["deck"] for g in games)
    windows = Counter()
    for game in games:
        deck = game["deck"]
        reached = set()
        for v in game["visits"]:
            ante, blind = v["ante"], v["blind"]
            stages[deck, ante, blind].append(v)
            if blind == "Boss":
                bosses[deck, ante, v["boss"]].append(v)
            if deck in ("b_black", "b_nebula", "b_red", "b_blue") and 1 <= ante <= 3:
                reached.add("early")
            if ante in (5, 6):
                reached.add("middle")
            if deck == "b_plasma" and 6 <= ante <= 8:
                reached.add("late")
        if reached:
            windows.update(reached | {"union"})
    # Hieroglyph and Petroglyph can lower the ante even below the starting ante.
    antes = sorted(set(range(1, 9)).union(a for _, a, _ in stages))
    rows = [_row(d, a, b, stages[d, a, b], decks[d]) for d in sorted(decks) for a in antes for b in BLINDS]
    if sum(r["failed"] for r in rows) != sum(not g["won"] for g in games):
        raise ValueError("blind failures do not reconcile with game losses")
    return {"games": len(games), "by_deck": decks, "wins": sum(g["won"] for g in games),
            "losses": sum(not g["won"] for g in games), "decisions": sum(g["n_actions"] for g in games),
            "windows": windows, "stages": rows,
            "bosses": [dict(_row(d, a, "Boss", vs, decks[d]), boss=b) for (d, a, b), vs in sorted(bosses.items())]}


def _inputs(run_dir, version, digest):
    run = json.loads((run_dir / harness.RUN_FILE).read_text())
    if version != run["run_version"] or version["wheel_sha256"] != versions.ADMITTED_WHEEL_SHA256:
        raise ValueError("wrong simulator version or unadmitted wheel")
    if versions.sha256_file(run_dir / records.RECORDS) != digest:
        raise ValueError("records digest mismatch")
    dev = panel.load_panel()
    settings = EvalSettings(reorder_mask=True)
    binding = {"run_version": version, "judge": JUDGE_VERSION, "record_format": records.RECORD_FORMAT,
               "visible_state": visible.FORMAT, "action_layer": settings.action_layer(),
               "eval_settings": settings.eval_settings(), "agent": run["agent"]}
    expected = {"panel": {"name": dev.name, "sha256": dev.sha256}, "run_format": harness.RUN_FORMAT, **binding}
    data = records.read(run_dir)
    if (any(run[k] != v for k, v in expected.items()) or data.duplicates or data.malformed
            or len(data.by_id) != len(dev.openings) or run["openings"]["count"] != len(dev.openings)):
        raise ValueError("invalid development panel or run binding")
    for o in dev.openings:
        rec = data.by_id.get(o.id)
        opening = {"panel": dev.name, "deck": o.deck, "seed": o.seed, "stake": panel.GOLD, "index": o.index, "id": o.id}
        if not rec or rec["opening"] != opening or any(rec[k] != v for k, v in binding.items()):
            raise ValueError(f"opening {o.index}: record binding mismatch")
    return dev, data.by_id, expected


def _save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":")) + "\n")
    tmp.replace(path)


def _one(job):
    rec, out, digest = job
    index = rec["opening"]["index"]
    path, receipt = out / f"{index}.jsonl.gz", out / f"{index}.json"
    if receipt.exists() and path.exists():
        game = json.loads(receipt.read_text())
        if (game["records_sha256"] != digest or game["index"] != index or not replay.matches(rec, game)
                or game["trace_sha256"] != versions.sha256_file(path)):
            raise ValueError(f"opening {index}: cached replay mismatch")
        return game, False
    try:
        game = trace(rec, path)
    except ValueError as error:
        raise ValueError(f"opening {index}: {error}") from error
    game.update(index=index, records_sha256=digest, trace_sha256=versions.sha256_file(path))
    _save(receipt, game)
    return game, True


def diagnose(run_dir, version, digest, out, *, workers=1, per_deck=None):
    """Replay a frozen development run or a stratified prefix for timing; resume only matched openings."""
    start = time.monotonic()
    dev, by_id, binding = _inputs(Path(run_dir), version, digest)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(by_id[o.id], out, digest) for o in dev.subset(per_deck)]
    games, fresh = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for game, played in pool.map(_one, jobs):
            games.append(game)
            if played:
                fresh.append(game)
    report = summarize(games)
    elapsed = time.monotonic() - start
    decisions = sum(g["n_actions"] for g in fresh)
    timing = {"workers": workers, "seconds": elapsed, "new_games": len(fresh), "new_decisions": decisions,
              "games_per_second": len(fresh) / elapsed, "decisions_per_second": decisions / elapsed}
    complete = len(games) == len(dev.openings)
    report.update(binding=binding, records_sha256=digest, complete=complete, timing=timing)
    _save(out / ("report.json" if complete else "prefix.json"), report)
    return report
