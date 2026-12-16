"""The per-game computation budget, enforced through the counting primitives, with fake agents over the real protocol
and a scripted environment (action 0 and action 1 are legal, action 0 first)."""
import pytest

from conftest import agent_cmd, fake_env_factory, make_panel
from jimbomind import budget, harness, records
from jimbomind.report import build_report
from jimbomind.simenv import EvalSettings

VERSION = {"simulator": "fake"}


def test_each_primitive_charges_its_units_and_refuses_what_the_game_cannot_pay():
    meters = {7: budget.Meter(1.0)}
    prims = budget.Primitives([7], meters)
    assert prims.forward([7], lambda: "ran") == "ran"            # the decision's first sample: free
    prims.network([7], 0.25, lambda: None)                         # another network: its FLOPs ratio per sample
    prims.simulate(7, lambda: None, calls=10)                      # simulator calls: the frozen factor each
    spent = 0.25 + 10 * budget.SIMULATOR_CALL_UNITS
    assert meters[7].spent == pytest.approx(spent)
    ran = []
    with pytest.raises(budget.BudgetExhausted):
        prims.forward([7], ran.append, 1)                          # a second sample costs 1: more than is left
    assert not ran and meters[7].spent == pytest.approx(spent)
    u = dict(zip(budget.USAGE, prims.usage(0.0)[0]))
    assert (u["first_forward"], u["network_samples"], u["simulator_calls"], u["refused"]) == (1, 0, 10, 1)
    assert u["units"] == pytest.approx(spent) and u["other_network_units"] == 0.25


def test_aids_served_together_keep_the_greedy_row_of_a_game_that_cannot_pay_and_serve_the_others():
    # Two rounds of one sample per decision; slot 2 has 1 unit, enough for its first round only. Its decision keeps the
    # greedy row, the round is served again for the others, and each game is charged its own samples.
    meters = {1: budget.Meter(5), 2: budget.Meter(1), 3: budget.Meter(5)}
    prims = budget.Primitives([1, 2, 3], meters)
    prims.forward([1, 2, 3], lambda: None)                           # each decision's free first forward
    served = []

    def run(requests):
        served.append(sorted(requests))
        return prims.forward(requests, lambda: [10 * s for s in requests])

    def aid(i, s):
        got = yield s
        got += yield s
        return [got]

    out = budget.with_fallback([[0], [0], [0]], [1, 2, 3], prims, aid, run=run)
    assert out.tolist() == [[20], [0], [60]]
    assert served == [[1, 2, 3], [1, 2, 3], [1, 3]]
    u = prims.usage(0.0)
    assert u[:, budget.USAGE.index("network_samples")].tolist() == [2, 1, 2]
    assert u[:, budget.USAGE.index("refused")].tolist() == [0, 1, 0]


def play(run_dir, scenarios, agent, batch=1, per_decision=False):
    p = make_panel(list(scenarios))
    harness.evaluate(run_dir, p, p.openings, agent_cmd(*agent), EvalSettings(), VERSION, batch=batch,
                     env_factory=fake_env_factory(scenarios), log=lambda m: None, per_decision=per_decision)
    return {r["opening"]["seed"]: r for r in records.read(run_dir).by_id.values()}


def test_budget_first_forward_free_exhaustion_falls_back_to_greedy_and_nothing_carries_over(run_dir):
    # 3 units per game; the aid spends 2 per decision. The first decision of a game can pay for it, then 1 unit is
    # left, which pays for no further aid: the primitive refuses and the decision keeps the greedy action 0.
    # Game AAAA runs first in the only slot (batch 1); BBBB starts with a fresh 3 units, not 1 or 4.
    r = play(run_dir, {"AAAAAAAA": {"end": "loss", "length": 2}, "BBBBBBBB": {"end": "loss", "length": 5}},
             ("budgeted", "3", "2"))
    a, b = r["AAAAAAAA"], r["BBBBBBBB"]
    assert [x[0] for x in a["actions"]] == [1, 0]
    assert [x[0] for x in b["actions"]] == [1, 0, 0, 0, 0]
    for rec, n in ((a, 2), (b, 5)):
        c = rec["compute"]
        # Every decision took its free first forward; only the aid's samples were charged.
        assert c["decisions"] == c["first_forwards"] == n
        assert c["budget"] == 3 and c["budgeted"]["units"] == c["budgeted"]["network_samples"] == 2
        assert c["refused_calls"] == n - 1
        assert rec["fault"] is None
    rep = build_report(run_dir)["compute"]
    assert rep["max_units"] == 2 and rep["refused_calls"] == 5


def test_decisions_over_the_outside_wall_time_limit_are_reported(run_dir):
    # Games in even slots spend 30 ms outside the primitives on their second decision and 30 ms inside a primitive on
    # their third; games in odd slots do neither. With two slots, each game is in one slot from start to end.
    r = play(run_dir, {"AAAAAAAA": {"end": "loss", "length": 4}, "BBBBBBBB": {"end": "loss", "length": 4}},
             ("slow", "30"), batch=2)
    slowed = [rec for rec in r.values() if rec["compute"]["decisions_over_outside_limit"]]
    plain = [rec for rec in r.values() if not rec["compute"]["decisions_over_outside_limit"]]
    assert len(slowed) == len(plain) == 1
    c = slowed[0]["compute"]
    assert c["decisions_over_outside_limit"] == 1 and c["max_outside_seconds"] >= 0.03
    assert c["primitive_seconds"] >= 0.03 and c["outside_limit_seconds"] == 0.010
    assert plain[0]["compute"]["max_outside_seconds"] < 0.010
    rep = build_report(run_dir)["compute"]
    assert rep["decisions_over_outside_limit"] == 1 and rep["games_over_outside_limit"] == 1


def test_a_reply_claiming_more_than_the_budget_is_an_agent_fault(run_dir):
    r = play(run_dir, {"AAAAAAAA": {"end": "loss", "length": 4}}, ("raw", "overspend"))
    (rec,) = r.values()
    assert rec["ending"] == records.AGENT_FAULT and rec["fault"]["kind"] == "budget_exceeded"
    # Over the budget at its first decision: the decision counts, as its forward does, though no action was taken.
    c = rec["compute"]
    assert rec["n_actions"] == 0 and c["decisions"] == c["first_forwards"] == c["all_attempts"]["decisions"] == 1


def test_per_decision_replies_received_before_a_failed_call_still_count(run_dir):
    # Two games in progress, one message per decision: the first game's reply arrives (1 unit, 30 ms outside the
    # primitives), then the agent exits on the second game's. Both games end as agent faults; the received reply
    # counts in its game's record, the failed call in none.
    r = play(run_dir, {"AAAAAAAA": {"end": "loss", "length": 4}, "BBBBBBBB": {"end": "loss", "length": 4}},
             ("spend-then-exit", "30"), batch=2, per_decision=True)
    assert len(r) == 2 and {rec["fault"]["kind"] for rec in r.values()} == {"agent_failure"}
    assert all(rec["n_actions"] == 0 for rec in r.values())
    (got,) = [rec["compute"] for rec in r.values() if rec["compute"]["decisions"]]
    (lost,) = [rec["compute"] for rec in r.values() if not rec["compute"]["decisions"]]
    assert got["decisions"] == got["first_forwards"] == got["all_attempts"]["decisions"] == 1
    assert got["budgeted"]["units"] == got["budgeted"]["network_samples"] == 1
    assert got["decisions_over_outside_limit"] == 1 and got["max_outside_seconds"] >= 0.03
    assert lost["first_forwards"] == lost["decisions_over_outside_limit"] == 0 and lost["budgeted"]["units"] == 0


def test_decisions_and_their_timing_count_over_the_attempts_environment_faults_replay(run_dir):
    # Batch 1: each game, every attempt of it, starts in slot 0, where the agent is slow outside the primitives on
    # its second decision. The simulator fails at the third step of LASTFAIL's every attempt and of ONCEFAIL's first.
    r = play(run_dir, {"LASTFAIL": {"end": "win", "length": 5, "crash_attempts": 99},
                       "ONCEFAIL": {"end": "win", "length": 5, "crash_attempts": 1}}, ("slow", "30"))
    last, once = r["LASTFAIL"], r["ONCEFAIL"]
    # The third try fails too: the record is that attempt's, three decisions replied to, two actions taken.
    c = last["compute"]
    assert last["ending"] == records.ENV_FAULT and last["n_actions"] == 2
    assert c["decisions"] == c["first_forwards"] == 3 and c["decisions_over_outside_limit"] == 1
    assert c["all_attempts"]["decisions"] == 9 and c["all_attempts"]["decisions_over_outside_limit"] == 3
    assert c["all_attempts"]["max_outside_seconds"] >= 0.03
    # The replay plays out: the lost attempt's slow decision is kept beside the recorded attempt's.
    c = once["compute"]
    assert once["ending"] == records.WON and once["n_actions"] == c["decisions"] == c["first_forwards"] == 5
    assert c["decisions_over_outside_limit"] == 1
    assert c["all_attempts"]["decisions"] == 8 and c["all_attempts"]["decisions_over_outside_limit"] == 2
    rep = build_report(run_dir)["compute"]
    assert rep["decisions_all_attempts"] == 17 and rep["decisions_over_outside_limit"] == 5
    assert rep["games_over_outside_limit"] == 2


def test_malformed_replies_are_agent_faults_and_the_evaluation_goes_on(run_dir, tmp_path):
    # Seven bytes cannot be decoded as int32s; the actions alone (4-byte aligned) lack the usage. Each fails the
    # games in progress; the harness restarts the agent for the next opening.
    for mode in ("odd", "short"):
        r = play(tmp_path / mode, {"AAAAAAAA": {"end": "loss", "length": 4}, "BBBBBBBB": {"end": "loss", "length": 4}},
                 ("raw", mode))
        assert len(r) == 2
        assert {rec["fault"]["kind"] for rec in r.values()} == {"agent_failure"}
        assert all("REPLY has" in rec["fault"]["message"] for rec in r.values())
