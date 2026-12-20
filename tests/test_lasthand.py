"""Last-hand misses: how the other plays of a lost blind's last decision are judged, on positions built on the real
simulator (a round of a Gold-stake game with its hand, jokers and blind replaced)."""
import json

import pytest

from jimbomind import lasthand

pytest.importorskip("antezero_sim")

import antezero_sim   # noqa: E402

SUITS = {"S": ("Spades", 0.004), "H": ("Hearts", 0.003), "C": ("Clubs", 0.002), "D": ("Diamonds", 0.001)}
RANKS = {**{str(r): r for r in range(2, 10)}, "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14}
BLOODSTONE, MISPRINT = "inject_joker 116 0 0", "inject_joker 26 0 0"   # 1 in 2: x1.5 Mult per Heart; +0 to 23 Mult
BONES = "inject_joker 106 0 0"
FOUR_ACES = ["S_A", "H_A", "C_A", "D_A", "S_2", "H_3", "C_5", "D_7"]


def _round_dump():
    game = antezero_sim.Game("LASTHAND", "b_red", 8)
    while game.phase != "round":
        codes = game.legal_codes()
        game.step(next((c for c in codes if c.startswith("select")), codes[0]))
    return json.loads(game.state_json())


def position(cards, target, jokers=(), face_down=()):
    """A decision before the last hand of a blind of `target` chips, none scored yet: the hand `cards` (codes such as
    "H_A"; the positions `face_down` turned face down) and the jokers `jokers` injects."""
    dump = _round_dump()
    hand = []
    for i, (template, code) in enumerate(zip(dump["hand"], cards)):
        suit, nominal = SUITS[code[0]]
        card = dict(template, card=code, rank=RANKS[code[2]], suit=suit, suit_nominal_original=nominal)
        hand.append(dict(card, facing="back") if i in face_down else card)
    injected = antezero_sim.Game("JOKERS")
    for code in jokers:
        injected.inject(code)
    dump.update(hand=hand, chips=0, hands_left=1, jokers=json.loads(injected.state_json())["jokers"],
                blind=dict(dump["blind"], chips=target))
    return lasthand._load(dump)


def every_play(game):
    return [p for m in lasthand.legal_sets(game) for p in lasthand.orders(m)]


def diagnose(game, played):
    return lasthand.diagnose(game, every_play(game), played, key="test")


@pytest.mark.parametrize("jokers", [(), (MISPRINT,)])
def test_a_play_that_beats_the_blind_whatever_chance_does_is_a_miss(jokers):
    # Four Aces score (60 + 4 x 11) x 7 = 728 against 300, whatever Misprint adds; the play made was a single Two.
    res = diagnose(position(FOUR_ACES, 300, jokers), (4,))
    assert res["outcome"] == lasthand.MISS and res["need"] == 300
    assert res["best"]["class"] == lasthand.GUARANTEED and {0, 1, 2, 3} <= set(res["best"]["play"])
    assert res["best"]["lowest_score"] >= 728


@pytest.mark.parametrize(("target", "jokers", "face_down", "outcome", "play_class"), [
    (2000, (BONES,), (), lasthand.MISS, lasthand.GUARANTEED),
    (4000, (BONES,), (), lasthand.NO_PASS, None),
    (4000, (BONES, MISPRINT), (), lasthand.LUCK_ONLY, lasthand.LUCKY),
    (2000, (BONES,), (4,), lasthand.UNRESOLVED, lasthand.UNPROVEN),
])
def test_mr_bones_can_pass_a_blind_below_target(target, jokers, face_down, outcome, play_class):
    # The Four Aces score 728 before Misprint: enough for the 500-chip save, but the 1,000-chip save needs luck.
    game = position(FOUR_ACES[:5], target, jokers, face_down=face_down)
    res = diagnose(game, (4,))
    assert res["outcome"] == outcome and res["best"]["class"] == play_class
    assert res["need"] == target
    assert res["best"]["lowest_score"] == 728
    assert {0, 1, 2, 3} <= set(res["best"]["play"])


@pytest.mark.parametrize("joker", [BLOODSTONE, MISPRINT])
def test_a_play_that_needs_a_lucky_trigger_is_not_a_miss(joker):
    # Every play of this all-Hearts hand falls one chip short unless Bloodstone fires or Misprint adds Mult.
    cards = ["H_2", "H_4", "H_6", "H_8", "H_T", "H_Q", "H_3", "H_5"]
    plain = position(cards, 10 ** 9)
    best = max(lasthand._play_result(plain, lasthand.steps(p, len(cards))).chips for p in every_play(plain))
    res = diagnose(position(cards, best + 1, (joker,)), (0,))
    assert res["outcome"] == lasthand.LUCK_ONLY and res["guaranteed"] == res["unproven"] == 0
    assert res["best"]["class"] == lasthand.LUCKY and res["best"]["lowest_score"] < res["need"]


def test_a_hand_of_one_card_leaves_no_other_play():
    res = diagnose(position(["S_A"], 300), (0,))
    assert res["outcome"] == lasthand.NO_OTHER_PLAY and res["best"] is None


def test_a_face_down_card_in_hand_leaves_the_game_unresolved():
    # The Four Aces still beat the blind in every world drawn, but the face-down card is only sampled, never covered.
    res = diagnose(position(FOUR_ACES, 300, face_down=(7,)), (4,))
    assert res["outcome"] == lasthand.UNRESOLVED and res["guaranteed"] == 0
    assert res["best"]["class"] == lasthand.UNPROVEN and res["best"]["sampled_only"] == ["face_down_cards"]


def test_plays_are_scored_in_the_order_the_wrapper_plays_the_picked_cards():
    # A Flush of Hearts with Hanging Chad, which retriggers the first card scored twice: picked first, the Ace adds
    # 2 x 11 chips, the Two 2 x 2. The wrapper (action 0) and the game's moves of the hand score each order alike.
    from jimbomind.simenv import EvalSettings, SimEnv

    game = position(["H_2", "H_9", "H_5", "S_3", "H_7", "C_6", "H_A", "D_8"], 10 ** 9, ("inject_joker 114 0 0",))
    scores = {}
    for picks in [(0, 1, 2, 4, 6), (6, 1, 2, 4, 0), (4, 6, 0, 2, 1)]:
        env, rows = SimEnv(EvalSettings()), lasthand._rows()
        env.reset_game(game, rows)
        scores[picks] = env.step(0, list(picks), rows)["hand_score"]
        assert scores[picks] == lasthand._play_result(game, lasthand.steps(picks, 8)).chips - game.chips
    assert scores[(6, 1, 2, 4, 0)] > scores[(0, 1, 2, 4, 6)]


class FewestCards:
    def greedy(self, rows):
        from jimbomind.search import VERB_ACTIONS

        legal = rows[2].nonzero()[0].tolist()
        a = lasthand.PLAY if lasthand.PLAY in legal else legal[0]
        picks = []
        if a in VERB_ACTIONS:
            lo, _, eligible = (int(x) for x in rows[3][VERB_ACTIONS.index(a)])
            picks = [i for i in range(32) if eligible >> i & 1][:lo]
        return [a, *picks]

    def log_probs(self, rows, actions):
        return [0.] * len(actions)


def lost_record(reorder_mask, seed="LASTHAND", *, change=None):
    """The record of a real Gold-stake game played by a fixed policy until it is lost: the first legal action, a play
    whenever one is legal, each with the fewest cards its pick spec allows (the first ones it lets be picked).
    Optionally substitute one (step, action) before continuing with the same policy."""
    from jimbomind import records
    from jimbomind.simenv import EvalSettings, SimEnv

    settings, rows = EvalSettings(reorder_mask=reorder_mask), lasthand._rows()
    env = SimEnv(settings)
    ante, actions = env.reset("b_red", seed, rows), []
    while True:
        a, *picks = change[1] if change and len(actions) == change[0] else FewestCards().greedy(rows)
        info = env.step(a, picks, rows)
        actions.append([a, *picks])
        ante = int(info["ante"])
        if info["terminated"]:
            break
    assert not info["won"]
    return {"opening": {"id": f"b_red/{seed}", "deck": "b_red", "seed": seed}, "won": False,
            "final_ante": ante, "ending": records.LOST, "softlock": bool(info["softlock"]), "n_actions": len(actions),
            "actions": actions, "eval_settings": settings.eval_settings(), "action_layer": settings.action_layer()}


@pytest.mark.parametrize("reorder_mask", [False, True])
def test_a_lost_game_is_diagnosed_from_its_record_alone(reorder_mask):
    rec = lost_record(reorder_mask)
    res = lasthand.diagnose_record(rec, worlds=4)
    assert res["outcome"] in (lasthand.MISS, lasthand.LUCK_ONLY, lasthand.NO_PASS), res
    assert res["played"] == rec["actions"][-1][1:] and res["other_plays"] > 0
    # A record whose actions do not reach its recorded ending is set apart, not diagnosed.
    assert lasthand.diagnose_record({**rec, "final_ante": rec["final_ante"] + 1})["outcome"] == lasthand.UNREPLAYABLE


def proof(game, played):
    from jimbomind import rescue, visible
    from jimbomind.simenv import EvalSettings, SimEnv

    env, rows = SimEnv(EvalSettings()), lasthand._rows()
    env.reset_game(game, rows)
    return rescue.prove(visible.decode(env.visible()), rows, played)


def test_only_the_order_with_enough_chips_can_be_chosen():
    # Same flush, but Hanging Chad must hit the Ace: (35 + 34 + 22) * 4 = 364.
    game = position(["H_2", "H_9", "H_5", "H_7", "H_A"], 364, ("inject_joker 114 0 0",))
    actions, _ = proof(game, [0, 0, 1, 2, 3, 4])
    assert (0, 4, 1, 2, 3, 0) in actions and all(a[1] == 4 for a in actions)


@pytest.mark.parametrize("target,jokers,down", [(729, (MISPRINT,), ()), (300, (), (4,)), (2000, (BONES,), ())])
def test_no_score_proof_from_chance_hidden_cards_or_a_save(target, jokers, down):
    assert not proof(position(FOUR_ACES[:5], target, jokers, down), [0, 4])[0]


def test_passing_one_blind_does_not_rescue_the_game():
    from jimbomind import rescue

    rec = lost_record(True, "RESCUE01")
    pair = rescue.pair(rec, FewestCards())
    assert not pair["original"]["passed"]
    assert pair["changed"]["passed"] and not pair["changed"]["won"]
    assert pair["changed"]["actions"][0] == rescue.diagnose(rec)["proofs"][0][0]
    assert pair["changed"]["n_actions"] > rec["n_actions"]
    with pytest.raises(lasthand.Unreplayable, match="ending mismatch"):
        rescue.pair(dict(rec, final_ante=99), FewestCards())


def test_preference_for_a_complete_play_beats_lexicographic_order():
    from jimbomind import rescue

    rec = lost_record(True, "RESCUE01")
    proofs = rescue.diagnose(rec)["proofs"]
    preferred = proofs[-1][0]
    assert preferred != proofs[0][0]

    class PreferLast(FewestCards):
        def log_probs(self, rows, actions):
            return [-0.1 if list(action) == preferred else -10.0 for action in actions]

    assert rescue.pair(rec, PreferLast())["changed"]["actions"][0] == preferred


def test_penultimate_reproduces_the_entire_original_suffix_and_changes_once():
    from jimbomind import penultimate, replay

    rec = lost_record(True, 'RESCUE01')
    result = penultimate.screen(rec, FewestCards())
    assert result['events'] == penultimate.screen(rec)['events']
    event, = result['events']
    assert event['step'] == 3 and event['risk'] == 'certain'
    pair = result['pair']
    assert pair['original']['actions'] == [[0, 0], [0, 0]]
    expected = lost_record(True, 'RESCUE01', change=(3, [0, 1, 2, 3, 4, 5]))
    assert pair['changed']['actions'] == expected['actions'][3:]
    assert replay.matches(expected, pair['changed'])
    assert pair['changed']['passed'] and not pair['changed']['won']
    with pytest.raises(lasthand.Unreplayable, match='trajectory'):
        penultimate.screen(dict(rec, actions=rec['actions'][:-1] + [[0, 1]]), FewestCards())
