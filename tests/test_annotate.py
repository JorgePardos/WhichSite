from whichsite.annotate import annotate, difficulty, mark_prior_resistant, site_geometry

from .conftest import make_item


def test_two_chlorines_on_one_ring_are_a_core_item():
    item = make_item(substrate="Clc1ncc(Cl)cn1", tier="hard")
    geometry = site_geometry(item)
    assert geometry.same_ring_system
    assert geometry.min_separation <= 3
    assert difficulty(item) == "core"


def test_distant_chlorines_stay_merely_hard():
    # chlorine on each end of a biphenyl ether: the distractor is far away
    item = make_item(substrate="Clc1ccc(Oc2ccc(Cl)cc2)cc1", tier="hard")
    geometry = site_geometry(item)
    assert not geometry.same_ring_system
    assert geometry.min_separation > 4
    assert difficulty(item) == "hard"


def test_easy_items_are_left_alone():
    item = make_item(substrate="Brc1ccc(F)cc1", tier="easy")
    assert difficulty(item) == "easy"


def test_prior_resistant_flags_what_the_prior_gets_wrong():
    trained_on = make_item(substrate="Clc1ncc(Cl)cn1", answer_index=1)
    # the same environments, but the other site reacts: the prior must fail here
    flipped = make_item(substrate="Clc1ncc(Cl)cn1", answer_index=4)
    flagged = mark_prior_resistant([trained_on], [flipped, trained_on])
    assert flagged[0].prior_resistant
    assert not flagged[1].prior_resistant


def test_annotate_is_idempotent():
    items = [make_item(substrate="Clc1ncc(Cl)cn1", tier="hard")]
    once = [i.tier for i in annotate(items)]
    twice = [i.tier for i in annotate(items)]
    assert once == twice == ["core"]
