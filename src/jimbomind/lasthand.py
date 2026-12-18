"""Last-hand misses of an evaluation's lost games, found offline from their records (no agent, no GPU).

A lost game's record is replayed on the simulator under its own bindings (simulator version, action layer with
`reorder_mask`, evaluation settings): it must reach the recorded ending (`replay.matches`), and its last action must be
the play that lost the blind. At that decision, before the play, the diagnostic takes the visible state through the
simulator-side projection (`visible.project`) and tries every other play the action layer can make there.
Consumables and the joker order stay as they are.

A play is the hand cards played, in the order they are played. The wrapper plays the cards that the boss forces into
the selection first and the picked cards after them in pick order, moving them in the hand to do so
(`hs_order_play`); the order matters to Hanging Chad, Photograph and the order of +Mult and xMult. Action 0 takes any
order of the cards it accepts; a declared hand (141-151) only those its pick rule accepts, which are tried one by one
where action 0 is not legal. The play is run on a copy of the game (`Game.step`) with the wrapper's moves of the hand.
It passes the blind if it enters round evaluation, including a save by Mr. Bones. The play made and the play reported
are checked against the wrapper's own score.

A play is *guaranteed* when it passes the blind in every outcome the visible information allows:

- Scoring's chance effects only ever add: Lucky Card (+20 Mult, $20), Bloodstone (x1.5 Mult), Space Joker (a level),
  Reserved Parking and Business Card (money, which Bull and Bootstraps pay for), Misprint (0 to 23 Mult). Their worst
  outcome, none firing and Misprint adding nothing, is scored on a lower-bound copy of the game (`lower_bound`):
  probabilities at 0, so that every "1 in N" roll fails, and each Misprint debuffed, so that it adds nothing. A roll
  the game makes certain (Oops! All 6s) failing there, or a debuffed Misprint's edition, only lowers the bound.
- The lower-bound copy is scored as it is and with its hidden parts drawn anew (`Game.resample_hidden`: the random
  streams, the draw order, which unseen cards lie face down) `worlds` times. The play must pass the blind with one and
  the same score in all of them, so that nothing left to chance moves it.
- What drawn worlds only sample, never cover, leaves a play unproven: face-down hand cards, face-down jokers (their
  order is hidden) and an active The Hook with cards left in hand (it discards two of them at random).

Each other play that passes the blind in the lower-bound copy as it is falls in one class: `guaranteed`; `unproven`
(it passes the blind in every lower-bound world, but the scores differ or something is only sampled); `lucky` (fails
in some lower-bound world). The game takes the first outcome that holds: `miss` (a guaranteed play: a last-hand miss),
`unresolved` (an unproven play: too little evidence), `luck_only` (a lucky play, or one that passes the blind in the
game as it was or in a draw of it), `no_pass` (other plays, none passing the blind in any world), `no_other_play`
(the action layer allows no other play). Set apart with `unresolved` are `unreplayable` games (a fault ended them, the
replay does not reach the recorded ending or reproduce the last decision, a copy of the game loaded from its state or
the wrapper scores a play differently, or the simulator fails) and `no_last_play` games (a softlock ended them, or
their last action is not a play). The worlds are drawn from seeds keyed by the opening, so a diagnosis repeats.

The results stay with the developer: nothing goes back to the agent, and a miss is not a game the agent would have won.
"""
import hashlib
import itertools
import json
import string
from typing import NamedTuple

import numpy as np

from . import records, replay, visible
from .panel import DECKS, GOLD
from .search import VERB_ACTIONS
from .simenv import EvalSettings, SimEnv

FORMAT = "last-hand-v1"
WORLDS = 16
PLAY = 0                            # play the picked cards
DECLARED = tuple(range(141, 152))   # play the picked cards as one of the eleven declared hands
PLAY_ACTIONS = (PLAY, *DECLARED)
PLAY_ROWS = [VERB_ACTIONS.index(a) for a in PLAY_ACTIONS]   # their rows of the card-pick specs
HOOK = "The Hook"
MISPRINT = "j_misprint"
SEED_CHARS = string.ascii_uppercase + string.digits

GUARANTEED, UNPROVEN, LUCKY = "guaranteed", "unproven", "lucky"
MISS, LUCK_ONLY, NO_PASS, NO_OTHER_PLAY = "miss", "luck_only", "no_pass", "no_other_play"
UNRESOLVED, UNREPLAYABLE, NO_LAST_PLAY = "unresolved", "unreplayable", "no_last_play"
OUTCOMES = (MISS, LUCK_ONLY, NO_PASS, NO_OTHER_PLAY, UNRESOLVED, UNREPLAYABLE, NO_LAST_PLAY)
SET_APART = (UNRESOLVED, UNREPLAYABLE, NO_LAST_PLAY)


class Unreplayable(Exception):
    """The game cannot be followed faithfully to its last play."""


def _load(dump: dict):
    import antezero_sim

    game = antezero_sim.Game("LASTHAND", dump["back"], dump["stake"])
    game.load_state(json.dumps(dump))
    return game


def lower_bound(dump: dict) -> dict:
    """The state dump `dump` with scoring's chance effects at their worst: probabilities at 0, each Misprint
    debuffed."""
    jokers = [dict(j, debuff=True) if j.get("key") == MISPRINT else j for j in dump["jokers"]]
    return {**dump, "probabilities": 0, "jokers": jokers}


def world_seed(key: str, i: int) -> str:
    """The seed of the `i`-th world drawn for the game `key`."""
    digest = hashlib.sha256(f"{key}/{i}".encode()).digest()
    return "".join(SEED_CHARS[b % len(SEED_CHARS)] for b in digest[:8])


def _worlds(game, key: str, worlds: int) -> list:
    """`game` and `worlds` copies of it with the hidden parts drawn anew."""
    out = [game]
    for i in range(worlds):
        w = game.clone()
        w.resample_hidden(world_seed(key, i))
        out.append(w)
    return out


def steps(play, n: int) -> tuple:
    """The game's action codes that play the hand positions `play` in that order from a hand of `n` cards: the moves
    the wrapper makes in the hand (`hs_order_play`: each card after the one picked before it), then the play."""
    hand, out = list(range(n)), []
    for before, card in zip(play, play[1:]):
        p, q = hand.index(card), hand.index(before)
        if p < q:
            hand.insert(q, hand.pop(p))
            out.append(f"move_hand {p} {q}")
    out.append(f"play {sum(1 << hand.index(c) for c in play)}")
    return tuple(out)


class _PlayResult(NamedTuple):
    chips: float
    passed: bool


def _play_result(game, codes) -> _PlayResult:
    """The round's chips and whether the blind passed after `codes` in a copy of `game`."""
    g = game.clone()
    for code in codes:
        g.step(code)
    return _PlayResult(g.chips, g.phase == "round_eval")


def legal_sets(game) -> list:
    """The sets of hand cards the game lets the player play now, as masks."""
    return [int(c.split()[1]) for c in game.legal_codes() if c.startswith("play ")]


def orders(mask: int, forced=()) -> list:
    """Every play of the hand cards `mask`: the `forced` positions first, then the others in each order."""
    free = [i for i in range(mask.bit_length()) if mask >> i & 1 and i not in forced]
    return [(*forced, *p) for p in itertools.permutations(free)]


def sampled_only(state: dict, play) -> list:
    """What drawn worlds only sample for the play `play` (hand positions) in the visible state `state`."""
    out = []
    if any(c.get("facing") == "back" for c in state["hand"]):
        out.append("face_down_cards")
    if any(c.get("facing") == "back" for c in state["jokers"]):
        out.append("face_down_jokers")
    blind = state["blind"]
    if blind["name"] == HOOK and not blind["disabled"] and len(play) < len(state["hand"]):
        out.append("the_hook")
    return out


def diagnose(game, plays, played, *, key: str, worlds: int = WORLDS) -> dict:
    """The diagnosis at the decision `game` (an `antezero_sim.Game` before the last play of a lost blind) of the plays
    `plays` (tuples of hand positions in the order played) the action layer can make there, other than `played`, the
    play made. `key` keys the drawn worlds. Raises Unreplayable if reloading the game from its state changes the score
    or whether the blind passes for the play made or the play reported.
    """
    dump = json.loads(game.state_json())
    state = visible.project(dump, game.legal_codes())
    chips, target, n = state["chips"], state["blind"]["chips"], len(state["hand"])
    played = tuple(played)
    plan = {p: steps(p, n) for p in dict.fromkeys(map(tuple, plays)) if p != played}
    low = _worlds(_load(lower_bound(dump)), key, worlds)
    first = {p: _play_result(low[0], codes) for p, codes in plan.items()}
    found = {GUARANTEED: [], UNPROVEN: [], LUCKY: []}
    for p, start in first.items():
        if not start.passed:
            continue
        lowest = highest = start.chips
        passed_everywhere = True
        for w in low[1:]:
            result = _play_result(w, plan[p])
            lowest, highest = min(lowest, result.chips), max(highest, result.chips)
            passed_everywhere &= result.passed
        if not passed_everywhere:
            found[LUCKY].append((p, lowest, {}))
        else:
            why = {"scores_vary": lowest != highest, "sampled_only": sampled_only(state, p)}
            found[UNPROVEN if why["scores_vary"] or why["sampled_only"] else GUARANTEED].append((p, lowest, why))
    if found[GUARANTEED]:
        out = MISS
    elif found[UNPROVEN]:
        out = UNRESOLVED
    elif found[LUCKY]:
        out = LUCK_ONLY
    elif not plan:
        out = NO_OTHER_PLAY
    else:
        # Some play passing the blind where chance favours it: in the game as it was or a draw of it.
        real = _worlds(game, key, worlds)
        reach = next((p for p in sorted(plan, key=lambda p: -first[p].chips)
                      if any(_play_result(w, plan[p]).passed for w in real)), None)
        if reach is None:
            out = NO_PASS
        else:
            out = LUCK_ONLY
            found[LUCKY].append((reach, first[reach].chips, {}))
    best = None
    for cls in (GUARANTEED, UNPROVEN, LUCKY):
        if found[cls]:
            p, lowest, why = max(found[cls], key=lambda x: x[1])
            best = {"play": list(p), "class": cls, "lowest_score": lowest - chips, **why}
            break
    if best is None and plan:
        p = max(plan, key=lambda p: first[p].chips)
        best = {"play": list(p), "class": None, "lowest_score": first[p].chips - chips}
    reloaded = _load(dump)
    played_codes = steps(played, n)
    played_result = _play_result(game, played_codes)
    if _play_result(reloaded, played_codes) != played_result:
        raise Unreplayable(f"a copy of the game loaded from its state settles the play {list(played)} differently")
    if best:
        best_codes = plan[tuple(best["play"])]
        if _play_result(reloaded, best_codes) != _play_result(game, best_codes):
            raise Unreplayable(f"a copy of the game loaded from its state settles the play {best['play']} differently")
    return {"outcome": out, "blind": state["blind"]["name"], "ante": state["ante"], "need": target - chips,
            "hands_left": state["hands_left"], "played": list(played),
            "played_score": played_result.chips - chips, "other_plays": len(plan),
            "guaranteed": len(found[GUARANTEED]), "unproven": len(found[UNPROVEN]), "best": best}


def _rows():
    d = SimEnv.dims()
    return (np.zeros(d[0], np.float32), np.zeros(d[1], np.float32), np.zeros(d[2], np.uint8),
            np.zeros((d[3], 3), np.int32), np.zeros(d[4], np.int32))


class _Point:
    """Copies of a wrapper environment at one decision, replayed from the script that leads there."""

    def __init__(self, options: dict, script: str):
        import antezero_sim

        n = sum(1 for ln in script.splitlines() if ln.split("#", 1)[0].strip()) - 1   # the header line
        self.pool = antezero_sim.StartPool()
        [point] = self.pool.add(script, [n])
        self.env = antezero_sim.BalatroCoreEnv(**options)
        self.env.set_start(self.pool, point, False)
        self.rows = _rows()

    def reset(self):
        self.env.reset_into(None, "LASTHAND", *self.rows)
        return self.rows

    def step(self, action: int, picks) -> dict:
        self.reset()
        return self.env.step_into(action, list(picks), *self.rows)

    def takes(self, verbs, picks):
        """The first of `verbs` the wrapper takes with `picks`, or None."""
        return next((v for v in verbs if not self.step(v, picks)["illegal"]), None)


def _replay_to_last(rec):
    """The wrapper environment of the record's game at its last decision (recording its script), its rows and
    options."""
    import antezero_sim

    o = rec["opening"]
    options = SimEnv.options(EvalSettings.from_record(rec))
    env, rows = antezero_sim.BalatroCoreEnv(**options, record=True), _rows()
    env.set_deck(o["deck"], GOLD)
    env.reset_into(None, o["seed"], *rows)
    for i, (a, *picks) in enumerate(rec["actions"][:-1], 1):
        info = env.step_into(a, picks, *rows)
        if info["illegal"] or info["terminated"]:
            raise Unreplayable(f"action {i} of the record {'is refused' if info['illegal'] else 'ends the game'}")
    return env, rows, options


def _layer_plays(point, game, mask, forced) -> list:
    """The plays the action layer can make at the decision: each order of each legal set of hand cards that holds the
    `forced` positions and that action 0 takes (any order), or a declared hand takes in that order."""
    fmask = sum(1 << i for i in forced)
    declared = [v for v in DECLARED if mask[v]]
    out = []
    for m in legal_sets(game):
        if (m & fmask) != fmask:
            continue
        every = orders(m, forced)
        if mask[PLAY] and point.takes([PLAY], every[0][len(forced):]) is not None:
            out += every
        elif declared:
            out += [p for p in every if point.takes(declared, p[len(forced):]) is not None]
    return out


def diagnose_record(rec, *, worlds: int = WORLDS) -> dict:
    """The diagnosis of one lost game from its record: its id, deck and outcome, with `why` for a game set apart."""
    o = rec["opening"]
    head = {"id": o["id"], "deck": o["deck"]}
    if rec["won"]:
        raise ValueError(f"{o['id']} was won")
    if rec["ending"] != records.LOST:
        return {**head, "outcome": UNREPLAYABLE, "why": f"the game ended in {rec['ending']}"}
    if rec["softlock"]:
        return {**head, "outcome": NO_LAST_PLAY, "why": "a softlock ended the game"}
    if not rec["actions"] or rec["actions"][-1][0] not in PLAY_ACTIONS:
        return {**head, "outcome": NO_LAST_PLAY, "why": "the last action is not a play"}
    try:
        if not replay.matches(rec, replay.replay(rec)):
            raise Unreplayable("the replay does not reach the recorded ending")
        env, rows, options = _replay_to_last(rec)
        point = _Point(options, env.script())
        prow = point.reset()
        game = env.game()
        # The point does not know the last action was a joker reorder (no second one is legal): compare the rest, and
        # of the actions and their card-pick specs, the plays.
        if not (all(np.array_equal(prow[k], rows[k]) for k in (0, 1, 4))
                and np.array_equal(prow[2][list(PLAY_ACTIONS)], rows[2][list(PLAY_ACTIONS)])
                and np.array_equal(prow[3][PLAY_ROWS], rows[3][PLAY_ROWS])
                and json.loads(point.env.game().state_json()) == json.loads(game.state_json())):
            raise Unreplayable("the replayed script does not reproduce the last decision")
        hand = json.loads(game.state_json())["hand"]
        forced = tuple(i for i, c in enumerate(hand) if c["ability"].get("forced_selection"))
        a, *picks = rec["actions"][-1]
        played = (*forced, *picks)
        res = diagnose(game, _layer_plays(point, game, rows[2], forced), played, key=o["id"], worlds=worlds)
        # The wrapper scores the play made, and the play reported, as the game's moves of the hand do.
        checks = [(a, played)]
        if res["best"]:
            best = tuple(res["best"]["play"])
            verbs = [v for v in PLAY_ACTIONS if rows[2][v]]
            checks.append((point.takes(verbs, best[len(forced):]), best))
        for verb, play in checks:
            info = point.step(verb, play[len(forced):])
            if info["illegal"] or info["hand_score"] != _play_result(game, steps(play, len(hand))).chips - game.chips:
                raise Unreplayable(f"the wrapper does not score the play {list(play)} as the game's moves of the hand")
        return {**head, **res}
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as e:   # noqa: BLE001 -- Rust panics arrive as PyO3's PanicException
        why = str(e) if isinstance(e, Unreplayable) else f"{type(e).__name__}: {e}"
        return {**head, "outcome": UNREPLAYABLE, "why": why}


def _tally(games) -> dict:
    n = len(games)
    counts = {o: sum(g["outcome"] == o for g in games) for o in OUTCOMES}
    apart = sum(counts[o] for o in SET_APART)
    return {"lost": n, **counts, "set_apart": apart, "miss_share": counts[MISS] / n if n else None,
            "miss_share_decided": counts[MISS] / (n - apart) if n > apart else None}


def summary(games, *, worlds: int = WORLDS) -> dict:
    """The report of a run's diagnosed lost games: outcome counts and the share of misses among the lost games and
    among those decided (not set apart), for all decks and each, with every game's diagnosis."""
    decks = [d for d in DECKS if any(g["deck"] == d for g in games)]
    why = {}
    for g in games:
        if "why" in g:
            why[g["why"]] = why.get(g["why"], 0) + 1
    return {"format": FORMAT, "worlds": worlds, "all": _tally(games),
            "by_deck": {d: _tally([g for g in games if g["deck"] == d]) for d in decks},
            "set_apart_why": dict(sorted(why.items(), key=lambda kv: -kv[1])), "games": games}


def diagnose_run(recs, *, worlds: int = WORLDS, log=None) -> dict:
    """The report (`summary`) of the lost games among the records `recs`."""
    lost = [r for r in recs if not r["won"]]
    games = []
    for i, r in enumerate(lost, 1):
        games.append(diagnose_record(r, worlds=worlds))
        if log and (i % 100 == 0 or i == len(lost)):
            log(f"{i} of {len(lost)} lost games diagnosed")
    return summary(games, worlds=worlds)


def _pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def render(rep: dict) -> str:
    a = rep["all"]
    lines = [f"last-hand misses ({rep['format']}), {rep['worlds']} drawn worlds a play",
             f"lost games {a['lost']}: miss {a[MISS]} ({_pct(a['miss_share'])} of the lost, "
             f"{_pct(a['miss_share_decided'])} of the {a['lost'] - a['set_apart']} decided); luck only {a[LUCK_ONLY]}, "
             f"no pass {a[NO_PASS]}, no other play {a[NO_OTHER_PLAY]}",
             f"set apart {a['set_apart']}: unresolved {a[UNRESOLVED]}, unreplayable {a[UNREPLAYABLE]}, "
             f"no last play {a[NO_LAST_PLAY]}",
             "",
             f"{'deck':<12}{'lost':>6}{'miss':>6}{'share':>8}{'decided':>9}{'luck':>6}{'no-pass':>9}{'no-other':>10}"
             f"{'unresolved':>12}{'unreplay':>10}{'no-last':>9}"]
    for d, t in [*rep["by_deck"].items(), ("all", a)]:
        lines.append(f"{d:<12}{t['lost']:>6}{t[MISS]:>6}{_pct(t['miss_share']):>8}{_pct(t['miss_share_decided']):>9}"
                     f"{t[LUCK_ONLY]:>6}{t[NO_PASS]:>9}{t[NO_OTHER_PLAY]:>10}{t[UNRESOLVED]:>12}"
                     f"{t[UNREPLAYABLE]:>10}{t[NO_LAST_PLAY]:>9}")
    if rep["set_apart_why"]:
        lines += ["", "why games were set apart:"]
        lines += [f"  {n:>5}  {w}" for w, n in rep["set_apart_why"].items()]
    return "\n".join(lines) + "\n"
