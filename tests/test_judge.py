"""The judge on synthetic trajectories of the four endgame cases. Each step carries the environment's own fields,
including the win flag `won` and the last round's `score`, set the way an environment may misreport them; the judge
must give the same answer whatever they say."""
import pytest

from jimbomind.judge import judge


def step(ante, blinds=0, **env_fields):
    return {"ante": ante, "blinds": blinds, **env_fields}


def lead_in():
    """Ante 7's boss beaten, then ante 8's small and big blinds and the shops between."""
    return [step(7, 0), step(8, 1), step(8, 0), step(8, 0), step(8, 1), step(8, 0), step(8, 1), step(8, 0)]


@pytest.mark.parametrize("flag", [True, False])
def test_loss_to_the_final_boss_is_a_loss_even_when_the_env_flags_a_win(flag):
    t = lead_in() + [step(8, 0), step(8, 0, terminated=True, won=flag, score=1200.0)]
    assert judge(7, t) is False


@pytest.mark.parametrize("flag", [True, False])
def test_beating_the_ante_8_boss_is_a_win(flag):
    t = lead_in() + [step(8, 0), step(9, 1, terminated=True, won=flag, score=90000.0)]
    assert judge(7, t) is True


@pytest.mark.parametrize("flag", [True, False])
def test_mr_bones_save_at_the_final_boss_is_a_win(flag):
    """The round ends without a game over although the score fell short of the blind (Mr. Bones' save at 25%)."""
    t = lead_in() + [step(8, 0, blind_chips=80000.0), step(9, 1, terminated=True, won=flag, score=25000.0,
                                                            blind_chips=80000.0, jokers_destroyed=["j_mr_bones"])]
    assert judge(7, t) is True


@pytest.mark.parametrize("flag", [True, False])
def test_losing_in_endless_mode_after_the_win_is_still_a_win(flag):
    t = lead_in() + [step(9, 1), step(9, 0), step(9, 1), step(9, 0), step(9, 0, terminated=True, won=flag)]
    assert judge(7, t) is True


def test_ante_9_reached_without_beating_ante_8_boss_in_that_step_is_not_a_win():
    """A step that ends no round cannot win, even if the ante it reports is 9."""
    assert judge(8, [step(9, 0)]) is False


def test_beating_ante_7_boss_is_not_a_win():
    assert judge(7, [step(8, 1)]) is False
