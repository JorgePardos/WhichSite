from whichsite.grade import extract_answer, grade_product, grade_site, same_molecule


def test_extract_answer_takes_the_last_answer_line():
    assert extract_answer("ANSWER: 3\nsecond thought\nANSWER: 7") == "7"
    assert extract_answer("no answer here") is None


def test_grade_site_accepts_the_mapped_index(item):
    assert grade_site(item, f"reasoning\nANSWER: {item.answer_index}").correct


def test_grade_site_rejects_a_site_that_was_not_offered(item):
    result = grade_site(item, "ANSWER: 99")
    assert not result.correct
    assert result.reason == "site_not_offered"


def test_grade_site_reports_unparsable_replies(item):
    assert grade_site(item, "I think the chlorine reacts").reason == "unparsable"


def test_grade_product_matches_an_equivalent_smiles(item):
    other_writing = "C(C)Nc1ncc(Cl)cn1"
    assert same_molecule(other_writing, item.product)
    assert grade_product(item, f"ANSWER: {other_writing}").correct


def test_grade_product_rejects_invalid_smiles(item):
    assert grade_product(item, "ANSWER: not-a-molecule").reason == "invalid_smiles"


def test_grade_product_ignores_atom_maps(item):
    assert grade_product(item, "ANSWER: CC[NH:1]c1ncc(Cl)cn1").correct
