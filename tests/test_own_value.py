"""The bookkeeping of what states are worth, on runs whose chances are known."""

import pytest

torch = pytest.importorskip("torch")

from jimbomind.own import value  # noqa: E402

BLINDS = 6


def runs(chances, decisions, generator, seats, sure=0.15, back=0.1):
    """A toy game: each decision faces a blind and passes it with its chance, or now and then for sure; now and then a voucher
    takes the run back three blinds first. Returns places, lost and over as [time, seat], and the places after."""
    place = torch.zeros(seats, dtype=torch.long)
    out = {"place": [], "lost": [], "over": []}
    chance = lambda p: torch.rand(seats, generator=generator) < p
    for _ in range(decisions):
        out["place"].append(place.clone())
        fell = chance(back) & (place >= 3)
        lost = ~(fell | chance(sure) | chance(chances[place]))
        after = torch.where(fell, place - 3, place + 1)
        over = lost | ~fell & (after == BLINDS)
        out["lost"].append(lost)
        out["over"].append(over)
        place = torch.where(over, 0, after)
    return {k: torch.stack(v) for k, v in out.items()}, place


def taught(d, last, q_last, q=None, trace=1.0):
    q = torch.full((*d["lost"].shape, BLINDS), 0.5) if q is None else q
    said = torch.cat([value.reach(q, d["place"]), value.reach(q_last, last)[None]])
    past = value.survival(d["place"], d["lost"], d["over"], said, trace)
    got, passed = value.labels(past, d["place"])
    # Of the part that got to a blind, the share that got past it; and that part.
    return past, torch.where(got > 0, passed / got.clamp_min(1e-30), 0.0), got


@pytest.fixture
def chances():
    return torch.tensor([0.95, 0.9, 0.85, 0.8, 0.9, 0.7])


def test_decided_targets_do_not_depend_on_where_the_rollout_stops(chances):
    d, last = runs(chances, 60, torch.Generator().manual_seed(1), 400)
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
    no = torch.tensor([[False]])
    d = {"place": place, "lost": no, "over": no}
    _, target, weight = taught(d, last, torch.tensor([[0.9, 0.8, 0.7, 0.6, 0.5, 0.4]]))
    assert target[0, 0, 4].item() == pytest.approx(0.8 * 0.7 * 0.6 * 0.5)
    assert target[0, 0, 5].item() == pytest.approx(0.4)
    assert weight[0, 0].tolist() == pytest.approx([0, 0, 0, 0, 1, 0.8 * 0.7 * 0.6 * 0.5])


def fitted(d, last, q_last, q=None, trace=1.0):
    """The best guess of one who knows only the blind the run stands at: the weighted mean target per place."""
    _, target, weight = taught(d, last, q_last, q, trace)
    q = torch.ones(BLINDS, BLINDS)
    for at in range(BLINDS):
        here = d["place"] == at
        q[at] = (target[here] * weight[here]).sum(0) / weight[here].sum(0).clamp_min(1e-9)
    return q


@pytest.mark.parametrize("trace", [1.0, 0.8])
def test_the_product_of_passing_chances_is_the_chance_to_win(chances, trace):
    """Learned from short rollouts that end mid-run, again and again, against counting whole runs."""
    generator = torch.Generator().manual_seed(2)
    q = torch.full((BLINDS, BLINDS), 0.5)
    for _ in range(25):
        d, last = runs(chances, 8, generator, 40000)
        # Seats restart at blind 0 here, so every place is seen from its beginning.
        q = fitted(d, last, q[last], q[d["place"]], trace)
    at = torch.arange(BLINDS)
    told = torch.where(at >= at[:, None], q, 1.0).prod(-1)
    d, last = runs(chances, 200, generator, 20000)
    survived, _, _ = taught(d, last, q[last])
    for place in range(BLINDS):
        here = (d["place"] == place)[:100]  # long enough before the end for every run to finish
        truth = survived[:100][here][:, -1].mean()
        assert told[place].item() == pytest.approx(truth.item(), abs=0.012), place


def test_the_luck_of_a_deal_is_kept_from_the_decision_that_brought_it():
    """The first of two decisions at a blind leads to a shop that is worth more than such shops are on average."""
    place, no = torch.tensor([[2], [2]]), torch.zeros(2, 1, dtype=torch.bool)
    said = value.reach(torch.rand(3, 1, BLINDS, generator=torch.Generator().manual_seed(4)), torch.tensor([[2], [2], [3]]))
    luck = torch.zeros(2, 1, BLINDS)
    luck[0] = 0.1
    plain, fair = (value.survival(place, no, no, said, 1.0, x) for x in (None, luck))
    assert torch.allclose(fair[0, 0, 2:], plain[0, 0, 2:] - 0.1) and torch.equal(fair[1], plain[1])
    assert torch.equal(fair[0, 0, :2], plain[0, 0, :2])
    # Nor is it blamed for the end of a run that such decisions mostly survive.
    end = torch.tensor([[True]])
    lost = value.survival(place[:1], end, end, said[:2], 1.0, torch.full((1, 1, BLINDS), -0.75))
    assert lost[0, 0].tolist() == [1, 1, 0.75, 0.75, 0.75, 0.75]


def test_the_loss_draws_the_chances_to_the_share_that_passed():
    logits = torch.tensor([[0.3, -1.0, 2.0], [0.0, 0.0, 0.0]], requires_grad=True)
    got, past = torch.tensor([[1.0, 0.5, 0.0], [1.0, 1.1, 0.4]]), torch.tensor([[0.5, 0.4, 0.0], [1.1, 0.4, -0.1]])
    value.passing_loss(logits, got, past).mean().backward()
    assert torch.allclose(logits.grad, (got * logits.detach().sigmoid() - past) / 2)


def test_advantages_add_up_to_the_prize_and_average_to_nothing(chances):
    generator = torch.Generator().manual_seed(3)
    q = torch.full((BLINDS, BLINDS), 0.5)
    for _ in range(25):
        d, last = runs(chances, 8, generator, 40000, back=0.0)
        q = fitted(d, last, q[last])
    d, last = runs(chances, 40, generator, 20000, back=0.0)
    for prize in (torch.tensor([0.0] * 5 + [1.0]), torch.tensor([0.1] * 5 + [0.5])):
        places = torch.cat([d["place"], last[None]])
        best = value.furthest(d["place"], d["over"], last, torch.zeros(20000, dtype=torch.long))
        assert torch.equal(best, places)
        had, v = value.paid(best, prize), value.worth(q[places], places, best, prize)
        then = torch.where(d["over"], torch.where(d["lost"], had[:-1], prize.sum()), (had + v)[1:])
        a = value.advantages(d["over"], had[:-1], v[:-1], then, 1.0)
        assert a.mean().abs() < 0.01
        # With a full trace, the first decision's advantage is what its run was paid less what it was worth.
        survived, _, _ = taught(d, last, q[last])
        closed = d["over"].any(0)
        assert torch.allclose(a[0][closed], ((survived[0] * prize).sum(-1) - v[0])[closed], atol=1e-5)
