"""The survival critic's bookkeeping on runs whose chances are known."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("jimbomind_native")

from jimbomind.own import value  # noqa: E402

BLINDS = 6


def runs(chances, decisions, generator, seats, skip=0.15, back=0.1):
    """A toy game: each decision faces a blind and passes it with its chance (or skips it for sure); now and then a
    voucher takes the run back three blinds first. Returns places, over, end as [time, seat] and the places after."""
    place = torch.zeros(seats, dtype=torch.long)
    out = {"place": [], "over": [], "end": []}
    for _ in range(decisions):
        out["place"].append(place.clone())
        now = place.clone()
        fell = (torch.rand(seats, generator=generator) < back) & (place >= 3)
        skipped = torch.rand(seats, generator=generator) < skip
        passed = skipped | (torch.rand(seats, generator=generator) < chances[place])
        after = torch.where(fell, place - 3, place + passed.long())
        lost, won = ~fell & ~passed, ~fell & (after == BLINDS)
        out["over"].append(lost | won)
        out["end"].append(torch.where(won, BLINDS, now))
        place = torch.where(lost | won, 0, after)
    return {k: torch.stack(v) for k, v in out.items()}, place


@pytest.fixture
def chances():
    return torch.tensor([0.95, 0.9, 0.85, 0.8, 0.9, 0.7])


def test_decided_targets_do_not_depend_on_where_the_rollout_stops(chances):
    d, last = runs(chances, 60, torch.Generator().manual_seed(1), 400)
    q_last = torch.rand(400, BLINDS)
    far, closed = value.progress(d["place"], last, d["over"], d["end"])
    target, weight = value.labels(d["place"], far, closed, last, q_last)
    cut = 25
    far_, closed_ = value.progress(d["place"][:cut], d["place"][cut], d["over"][:cut], d["end"][:cut])
    target_, weight_ = value.labels(d["place"][:cut], far_, closed_, d["place"][cut], q_last)
    assert closed_.any() and (~closed_).any()
    # Runs that ended before the cut teach the same; the others keep every blind passed so far.
    assert torch.equal(target[:cut][closed_], target_[closed_]) and torch.equal(weight[:cut][closed_], weight_[closed_])
    passed = (torch.arange(BLINDS) < far_[..., None]) & (torch.arange(BLINDS) >= d["place"][:cut, :, None])
    assert (target[:cut][passed] == 1).all() and (target_[passed] == 1).all()


def test_a_run_that_fell_back_has_to_pass_the_blinds_between_again():
    place = torch.tensor([[4]])
    q_last = torch.tensor([[0.9, 0.8, 0.7, 0.6, 0.5, 0.4]])
    last = torch.tensor([1])
    far, closed = value.progress(place, last, torch.tensor([[False]]), torch.tensor([[0]]))
    target, weight = value.labels(place, far, closed, last, q_last)
    assert far.item() == 4 and not closed.item()
    assert target[0, 0, 4].item() == pytest.approx(0.8 * 0.7 * 0.6 * 0.5)
    assert target[0, 0, 5].item() == pytest.approx(0.4)
    assert weight[0, 0].tolist() == pytest.approx([0, 0, 0, 0, 1, 0.8 * 0.7 * 0.6 * 0.5])


def fitted(d, last, q_last):
    """The best critic that knows only the blind it stands at: the weighted mean target per place."""
    far, closed = value.progress(d["place"], last, d["over"], d["end"])
    target, weight = value.labels(d["place"], far, closed, last, q_last)
    q = torch.ones(BLINDS, BLINDS)
    for at in range(BLINDS):
        here = d["place"] == at
        q[at] = (target[here] * weight[here]).sum(0) / weight[here].sum(0).clamp_min(1e-9)
    return q


def test_the_product_of_passing_chances_is_the_chance_to_win(chances):
    """Learned from short rollouts that end mid-run, again and again, against counting whole runs."""
    generator = torch.Generator().manual_seed(2)
    q = torch.full((BLINDS, BLINDS), 0.5)
    for _ in range(25):
        d, last = runs(chances, 8, generator, 40000)
        # Seats restart at blind 0 here, so every place is seen from its beginning.
        q = fitted(d, last, q[last])
    at = torch.arange(BLINDS)
    told = torch.where(at >= at[:, None], q, 1.0).prod(-1)
    d, last = runs(chances, 200, generator, 20000)
    far, closed = value.progress(d["place"], last, d["over"], d["end"])
    for place in range(BLINDS):
        here = (d["place"] == place)[:100]  # long enough before the end for every run to finish
        truth = (far[:100][here] == BLINDS).float().mean()
        assert told[place].item() == pytest.approx(truth.item(), abs=0.012), place


def test_advantages_add_up_to_the_prize_and_average_to_nothing(chances):
    generator = torch.Generator().manual_seed(3)
    q = torch.full((BLINDS, BLINDS), 0.5)
    for _ in range(25):
        d, last = runs(chances, 8, generator, 40000, back=0.0)
        q = fitted(d, last, q[last])
    d, last = runs(chances, 40, generator, 20000, back=0.0)
    for prize in (torch.tensor([0.0] * 5 + [1.0]), torch.tensor([0.1] * 5 + [0.5])):
        start = torch.zeros(20000, dtype=torch.long)
        a, best = value.advantages(d["place"], last, d["over"], d["end"], start, q[d["place"]], q[last], prize, 1.0)
        assert torch.equal(best, last)
        assert a.mean().abs() < 0.01
        # With a full trace, the first decision's advantage is what its run was paid less what it was worth.
        far, closed = value.progress(d["place"], last, d["over"], d["end"])
        paid = torch.cat([torch.zeros(1), prize.cumsum(0)])[far[0]]
        v = value.worth(q[d["place"][0]], d["place"][0], d["place"][0], prize)
        assert torch.allclose(a[0][closed[0]], (paid - v)[closed[0]], atol=1e-5)
