"""The bookkeeping of what states are worth, on runs whose chances are known."""

import pytest

torch = pytest.importorskip("torch")

from jimbomind.own import value  # noqa: E402

BLINDS = 6


def runs(chances, decisions, generator, seats, skip=0.15, back=0.1, tries=1):
    """A toy game: each decision faces a blind and passes it with its chance (or skips it for sure), tried `tries` times;
    now and then a voucher takes the run back three blinds first. Returns places, share, plays, over and won as
    [time, seat], and the places after."""
    place = torch.zeros(seats, dtype=torch.long)
    out = {"place": [], "share": [], "plays": [], "over": [], "won": []}
    for _ in range(decisions):
        out["place"].append(place.clone())
        fell = (torch.rand(seats, generator=generator) < back) & (place >= 3)
        skipped = torch.rand(seats, generator=generator) < skip
        cleared = (torch.rand(tries, seats, generator=generator) < chances[place]).float().mean(0)
        share = torch.where(fell | skipped, 1.0, cleared)
        after = torch.where(fell, place - 3, place + 1)
        lost, won = share == 0, ~fell & (share > 0) & (after == BLINDS)
        plays = torch.where(fell | skipped, 0, tries)
        for k, v in (("share", share), ("plays", plays), ("over", lost | won), ("won", won)):
            out[k].append(v)
        place = torch.where(lost | won, 0, after)
    return {k: torch.stack(v) for k, v in out.items()}, place


def taught(d, last, q_last, q=None, word=0.0, trace=1.0):
    q = torch.full((*d["share"].shape, BLINDS), 0.5) if q is None else q
    passes, goes = value.trust(d["share"], d["plays"], q.gather(-1, d["place"][..., None])[..., 0], word)
    said = torch.cat([value.reach(q, d["place"]), value.reach(q_last, last)[None]])
    past, on = value.survival(d["place"], d["share"], d["over"], passes, goes, said, trace)
    got, passed = value.labels(past, on, d["place"])
    # Of the part that got to a blind, the share that got past it; and that part.
    return past, torch.where(got > 0, passed / got.clamp_min(1e-30), 0.0), got


@pytest.fixture
def chances():
    return torch.tensor([0.95, 0.9, 0.85, 0.8, 0.9, 0.7])


@pytest.mark.parametrize("tries", [1, 4])
def test_decided_targets_do_not_depend_on_where_the_rollout_stops(chances, tries):
    d, last = runs(chances, 60, torch.Generator().manual_seed(1), 400, tries=tries)
    q_last = torch.rand(400, BLINDS)
    _, target, weight = taught(d, last, q_last)
    cut = 25
    early = {k: v[:cut] for k, v in d.items()}
    _, target_, weight_ = taught(early, d["place"][cut], q_last)
    closed = early["over"].flip(0).cumsum(0).flip(0).bool()
    assert closed.any() and (~closed).any()
    # Runs that ended before the cut teach the same; the others keep what they learned of the blinds passed so far.
    assert torch.equal(target[:cut][closed], target_[closed]) and torch.equal(weight[:cut][closed], weight_[closed])
    behind = (torch.arange(BLINDS) < d["place"][cut][:, None]) & ~closed[..., None]
    assert torch.equal(target[:cut][behind], target_[behind]) and torch.equal(weight[:cut][behind], weight_[behind])


def test_a_run_that_fell_back_has_to_pass_the_blinds_between_again():
    place, last = torch.tensor([[4]]), torch.tensor([1])
    d = {"place": place, "share": torch.tensor([[1.0]]), "plays": torch.tensor([[0]]), "over": torch.tensor([[False]])}
    _, target, weight = taught(d, last, torch.tensor([[0.9, 0.8, 0.7, 0.6, 0.5, 0.4]]))
    assert target[0, 0, 4].item() == pytest.approx(0.8 * 0.7 * 0.6 * 0.5)
    assert target[0, 0, 5].item() == pytest.approx(0.4)
    assert weight[0, 0].tolist() == pytest.approx([0, 0, 0, 0, 1, 0.8 * 0.7 * 0.6 * 0.5])


def fitted(d, last, q_last, q=None, word=0.0, trace=1.0):
    """The best guess of one who knows only the blind the run stands at: the weighted mean target per place."""
    _, target, weight = taught(d, last, q_last, q, word, trace)
    q = torch.ones(BLINDS, BLINDS)
    for at in range(BLINDS):
        here = d["place"] == at
        q[at] = (target[here] * weight[here]).sum(0) / weight[here].sum(0).clamp_min(1e-9)
    return q


@pytest.mark.parametrize(("tries", "word", "trace"), [(1, 0.0, 1.0), (4, 0.0, 1.0), (4, 0.0, 0.8), (1, 0.8, 1.0), (4, 0.8, 1.0)])
def test_the_product_of_passing_chances_is_the_chance_to_win(chances, tries, word, trace):
    """Learned from short rollouts that end mid-run, again and again, against counting whole runs played once."""
    generator = torch.Generator().manual_seed(2)
    q = torch.full((BLINDS, BLINDS), 0.5)
    for _ in range(25):
        d, last = runs(chances, 8, generator, 40000, tries=tries)
        # Seats restart at blind 0 here, so every place is seen from its beginning.
        # The word for a blind is about clearing it, not about skipping it: here the true chance.
        told = torch.where(torch.arange(BLINDS) == d["place"][..., None], chances, q[d["place"]]) if word else q[d["place"]]
        q = fitted(d, last, q[last], told, word, trace)
    at = torch.arange(BLINDS)
    told = torch.where(at >= at[:, None], q, 1.0).prod(-1)
    d, last = runs(chances, 200, generator, 20000)
    survived, _, _ = taught(d, last, q[last])
    for place in range(BLINDS):
        here = (d["place"] == place)[:100]  # long enough before the end for every run to finish
        truth = survived[:100][here][:, -1].mean()
        assert told[place].item() == pytest.approx(truth.item(), abs=0.012), place


def test_the_luck_of_a_blind_is_kept_from_the_decisions_before_it():
    """Two runs of three decisions at a blind of chance 0.6 that differ only in how its four plays went."""
    place = torch.tensor([[2, 2], [2, 2], [2, 2], [3, 0]])
    d = {
        "place": place, "share": torch.tensor([[1.0, 1.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0]]), "plays": torch.tensor([[0, 0], [0, 0], [4, 4], [0, 0]]),
        "over": torch.tensor([[False, False], [False, False], [False, True], [False, False]]),
    }
    q_last = torch.full((2, BLINDS), 0.5)
    _, target, weight = taught(d, torch.tensor([3, 0]), q_last, torch.full((4, 2, BLINDS), 0.6), 1.0)
    assert target[:2, :, 2].flatten().tolist() == pytest.approx([0.6] * 4)  # not told how the plays went
    assert target[2, :, 2].tolist() == [1.0, 0.0]  # the decision it was played with is
    # What comes later is learned from the run that goes on, for the lost one too.
    assert weight[0, :, 3].tolist() == pytest.approx([0.6 / (1 - 0.4**4), 0.0])
    assert target[0, 0, 3].item() == pytest.approx(0.5)


def test_the_luck_of_a_deal_is_kept_from_the_decision_that_brought_it():
    """The first of two decisions at a blind leads to a shop that is worth more than such shops are on average."""
    place, share = torch.tensor([[2], [2]]), torch.tensor([[1.0], [0.5]])
    said = value.reach(torch.rand(3, 1, BLINDS, generator=torch.Generator().manual_seed(4)), torch.tensor([[2], [2], [3]]))
    luck = torch.zeros(2, 1, BLINDS)
    luck[0] = 0.1
    plain, fair = (value.survival(place, share, share < 0, share, share, said, 1.0, x) for x in (None, luck))
    for a, b in zip(plain, fair):
        assert torch.allclose(b[0, 0, 2:], a[0, 0, 2:] - 0.1) and torch.equal(b[1], a[1])
        assert torch.equal(b[0, 0, :2], a[0, 0, :2])


def test_the_loss_draws_the_chances_to_the_share_that_passed():
    logits = torch.tensor([[0.3, -1.0, 2.0], [0.0, 0.0, 0.0]], requires_grad=True)
    got, past = torch.tensor([[1.0, 0.5, 0.0], [1.0, 1.1, 0.4]]), torch.tensor([[0.5, 0.4, 0.0], [1.1, 0.4, -0.1]])
    value.passing_loss(logits, got, past).backward()
    assert torch.allclose(logits.grad, (got * logits.detach().sigmoid() - past) / 2)


@pytest.mark.parametrize("tries", [1, 4])
def test_advantages_add_up_to_the_prize_and_average_to_nothing(chances, tries):
    generator = torch.Generator().manual_seed(3)
    q = torch.full((BLINDS, BLINDS), 0.5)
    for _ in range(25):
        d, last = runs(chances, 8, generator, 40000, back=0.0)
        q = fitted(d, last, q[last])
    d, last = runs(chances, 40, generator, 20000, back=0.0, tries=tries)
    for prize in (torch.tensor([0.0] * 5 + [1.0]), torch.tensor([0.1] * 5 + [0.5])):
        places = torch.cat([d["place"], last[None]])
        best = value.furthest(d["place"], d["over"], last, torch.zeros(20000, dtype=torch.long))
        assert torch.equal(best, places)
        had, v = value.paid(best, prize), value.worth(q[places], places, best, prize)
        a = value.advantages(d["share"], d["share"], d["over"], had[:-1], v[:-1], (had + v)[1:], prize, 1.0)
        assert a.mean().abs() < 0.01
        # With a full trace, the first decision's advantage is what its run was paid less what it was worth.
        survived, _, _ = taught(d, last, q[last])
        closed = d["over"].any(0)
        assert torch.allclose(a[0][closed], ((survived[0] * prize).sum(-1) - v[0])[closed], atol=1e-5)
        # Kept from how well the blinds went, the decisions before them see the same on average, with less noise.
        _, goes = value.trust(d["share"], d["plays"], chances[d["place"]], 0.8)
        b = value.advantages(d["share"], goes, d["over"], had[:-1], v[:-1], (had + v)[1:], prize, 1.0)
        assert (a - b).mean().abs() < 0.002
        assert b[0].std() < 0.9 * a[0].std() if tries > 1 else torch.equal(a, b)
