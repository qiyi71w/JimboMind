"""Offline, one-shot counterfactuals. Only prove() and the policy see decision inputs; neither takes a run record."""
from math import factorial

import numpy as np

from . import lasthand as lh
from . import records, replay, skeleton, visible
from .judge import Judge
from .simenv import EvalSettings, SimEnv


def proof_exclusions(state, play):
    reasons = lh.sampled_only(state, play)
    if reasons:
        return reasons
    jokers = {j['key'] for j in state['jokers']}
    # Matching the displayed counter doesn't establish the next payout: scoring ticks
    # before the hand counter advances, and a disabled joker can miss a tick.
    if 'j_loyalty_card' in jokers:
        return ['loyalty_countdown']
    if 'j_vampire' in jokers and any(c.get('key') == visible.STONE for c in state['hand']):
        return ['hidden_stone_rank']
    return []


def prove(state, rows, played):
    """Complete legal actions -> minimum hand score, and reasons for abstaining. No samples or game copies as input.

    At settlement the unknown draw order and future shop cannot affect the score. Exclude unknown held cards,
    joker order, random discards and Stone ranks that Vampire could expose. For the remaining scoring rolls use
    the pessimistic effects documented in lasthand. A save below the target isn't a score proof.
    """
    hand = state["hand"]
    reasons = proof_exclusions(state, hand)  # The Hook depends on the particular play, checked below.
    if reasons:
        return {}, reasons
    dump = skeleton.decode(state, rows[0], rng=np.random.default_rng(0))
    game = lh._load(lh.lower_bound(dump))
    layer, scratch = SimEnv(EvalSettings(reorder_mask=True)), lh._rows()
    layer.reset_game(game, scratch)
    verbs = [v for v in lh.PLAY_ACTIONS if rows[2][v]]
    if (not np.array_equal(rows[2][list(lh.PLAY_ACTIONS)], scratch[2][list(lh.PLAY_ACTIONS)])
            or not np.array_equal(rows[3][lh.PLAY_ROWS], scratch[3][lh.PLAY_ROWS])
            or not np.array_equal(rows[4], scratch[4])):
        return {}, ["play_layer_mismatch"]
    return alternatives(state, played, game, layer, scratch, verbs, lambda count, fn, *args: fn(*args))


def alternatives(state, played, game, layer, scratch, verbs, simulate):
    """Score ordered plays on the lower bound, then check each passing declaration with the wrapper."""
    hand = state["hand"]
    forced = tuple(i for i, c in enumerate(hand) if c.get("forced_selection"))
    original = (*forced, *played[1:])
    passing, skipped = {}, set()
    sets = []
    count = 0
    for mask in simulate(1, lh.legal_sets, game):
        if any(not mask & (1 << i) for i in forced):
            continue
        if why := lh.sampled_only(state, range(mask.bit_count())):
            skipped.update(why)
            continue
        sets.append(mask)
        count += factorial(mask.bit_count() - len(forced)) - (mask == sum(1 << i for i in original))

    def score():
        for mask in sets:
            for play in lh.orders(mask, forced):
                if play != original:
                    result = lh._play_result(game, lh.steps(play, len(hand)))
                    if result.passed and result.chips >= state["blind"]["chips"]:
                        yield play[len(forced):], result.chips - state["chips"]

    def check(winners):
        for picks, chips in winners:
            expressed = False
            for verb in verbs:
                step = layer.clone().step(verb, picks, scratch)
                if step["illegal"]:
                    continue
                if not step["blinds"] or step["hand_score"] != chips:
                    raise lh.Unreplayable("reconstructed wrapper score mismatch")
                passing[verb, *picks] = chips
                expressed = True
            if not expressed:
                skipped.add("inexpressible")

    if count:
        winners = simulate(count, lambda: list(score()))
        if winners:
            simulate(len(winners) * len(verbs), check, winners)
    return passing, sorted(skipped)


def _snapshot(env):
    s = visible.decode(env.visible())
    return {k: s[k] for k in ("ante", "blind_on_deck", "dollars", "interest_cap", "interest_amount", "back",
                              "modifiers", "jokers", "consumables", "hands", "unseen", "hand", "discard")}


def _restore(rec, step=-1):
    settings = EvalSettings.from_record(rec)
    env, rows = SimEnv(settings), lh._rows()
    opening = rec["opening"]
    judge = Judge(env.reset(opening["deck"], opening["seed"], rows))
    for a, *picks in rec["actions"][:step]:
        info = env.step(a, picks, rows)
        if info["illegal"] or info["terminated"] or info["truncated"] or judge.observe(info["ante"], info["blinds"]):
            raise lh.Unreplayable("record prefix mismatch")
    return env, rows, judge


def diagnose(rec):
    """Report the historical diagnostic and independently derive the set for continuation."""
    diagnostic = lh.diagnose_record(rec)
    actions, reasons = {}, []
    if diagnostic["outcome"] not in (lh.UNREPLAYABLE, lh.NO_LAST_PLAY):
        env, rows, _ = _restore(rec)
        actions, reasons = prove(visible.decode(env.visible()), rows, rec["actions"][-1])
    return {"diagnostic": diagnostic, "excluded": reasons,
            "proofs": [[list(a), score] for a, score in sorted(actions.items())]}


def _finish(env, rows, judge, action, limit, policy):
    actions, stages = [], []
    while True:
        actions.append(action)
        info = env.step(action[0], action[1:], rows)
        if info["illegal"]:
            raise lh.Unreplayable("illegal continuation")
        won = judge.observe(info["ante"], info["blinds"])
        if len(actions) == 1:
            passed, score = bool(info["blinds"]), info["hand_score"]
        if info["blinds"]:
            stages.append({"offset": len(actions), "after": _snapshot(env)})
        if won or info["terminated"]:
            ending = records.WON if won else records.LOST
            break
        if info["truncated"] or judge.steps >= limit:
            ending = records.AGENT_FAULT
            break
        action = policy.greedy(rows)
    return dict(ending=ending, won=won, softlock=bool(info["softlock"]) and not won, n_actions=judge.steps,
                final_ante=judge.ante, passed=passed, score=score, stages=stages, actions=actions, final=_snapshot(env))


def pair(rec, policy):
    """Recreate both branches from the same prefix. The only policy inputs are public rows and proven actions."""
    env, rows, judge = _restore(rec)
    proofs, _ = prove(visible.decode(env.visible()), rows, rec["actions"][-1])
    return continue_pair(rec, policy, env, rows, judge, proofs, last_hand=True)


def continue_pair(rec, policy, env, rows, judge, proofs, *, last_hand=False):
    """Branch at the current decision. The control must reproduce even the actions after it."""
    step = judge.steps
    start = _snapshot(env)
    original = policy.greedy(rows)
    if original != rec["actions"][step]:
        raise lh.Unreplayable("original model action mismatch")
    if not proofs:
        raise lh.Unreplayable("no reproducible alternative")
    actions = sorted(proofs)
    logp = policy.log_probs(rows, actions)
    if len(logp) != len(actions) or not np.isfinite(logp).all():
        raise ValueError("incomplete policy scores")
    best = int(np.argmax(logp))
    choice = actions[best]
    limit = rec["eval_settings"]["action_limit"]
    twin = env.clone()
    baseline = _finish(env, rows, judge, original, limit, policy)
    if baseline["actions"] != rec["actions"][step:]:
        raise lh.Unreplayable("original trajectory mismatch")
    if not replay.matches(rec, baseline) or (last_hand and baseline["passed"]):
        raise lh.Unreplayable("original ending mismatch")
    changed = _finish(twin, rows, Judge(start["ante"], steps=step), list(choice), limit, policy)
    if not changed["passed"] or changed["score"] < proofs[choice]:
        raise lh.Unreplayable("proof contradicted by actual play")
    return dict(before=start, original=baseline, changed=changed, floor=proofs[choice],
                log_probability=float(logp[best]), candidates=len(actions))
