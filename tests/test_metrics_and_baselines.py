from whichsite.baselines import HalogenOrder, PositionPrior, RandomChoice
from whichsite.metrics import bootstrap_accuracy, breakdown, paired_difference, score_items


def test_bootstrap_interval_brackets_the_accuracy():
    correct = [True] * 30 + [False] * 70
    score = bootstrap_accuracy(correct, [0.5] * 100, draws=2000, seed=0)
    assert score.accuracy == 0.3
    assert score.low < 0.3 < score.high
    assert not score.above_chance()


def test_bootstrap_is_reproducible():
    correct = [True, False] * 25
    first = bootstrap_accuracy(correct, [0.5] * 50, draws=500, seed=7)
    second = bootstrap_accuracy(correct, [0.5] * 50, draws=500, seed=7)
    assert (first.low, first.high) == (second.low, second.high)


def test_chance_level_follows_the_number_of_sites(items):
    score = score_items(items, [True] * len(items), draws=200)
    assert 0 < score.chance <= 0.5


def test_breakdown_splits_by_tier(items):
    result = breakdown(items, [True] * len(items), "tier", min_n=1)
    assert set(result) == {"easy", "hard"}


def test_paired_difference_is_zero_for_identical_systems():
    first = [True, False, True, True]
    observed, low, high = paired_difference(first, list(first), draws=500)
    assert observed == 0.0
    assert low == high == 0.0


def test_halogen_order_picks_the_best_leaving_group(items):
    model = HalogenOrder()
    bromo_vs_fluoro = items[1]
    chosen = model.predict(bromo_vs_fluoro)
    halogen = next(s.halogen for s in bromo_vs_fluoro.sites if s.index == chosen)
    assert halogen == "Br"


def test_random_choice_stays_inside_the_offered_sites(items):
    model = RandomChoice(seed=1)
    for item in items:
        assert model.predict(item) in {s.index for s in item.sites}


def test_position_prior_learns_from_the_training_split(items):
    model = PositionPrior().fit(items)
    for item in items:
        assert model.predict(item) == item.answer_index


def test_position_prior_falls_back_when_nothing_was_seen(items):
    model = PositionPrior().fit([])
    assert model.predict(items[1]) in {s.index for s in items[1].sites}
