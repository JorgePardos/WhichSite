import re

from whichsite.runner import evaluate, run_items


def oracle(items):
    """A model that reads the answer off the tagged substrate: it always wins."""
    index = {}
    for item in items:
        index[item.substrate] = item.answer_index

    def call(prompt: str) -> str:
        match = re.search(r"Substrate \(plain\): (\S+)", prompt)
        if match is None:  # the memorisation probe has another shape
            return "ANSWER: UNKNOWN"
        return f"ANSWER: {index[match.group(1)]}"

    return call


def always_first(prompt: str) -> str:
    first = re.search(r"Candidate sites:\n  (\d+)", prompt)
    return f"ANSWER: {first.group(1)}" if first else "ANSWER: UNKNOWN"


def test_run_items_grades_every_item(items):
    run = run_items(oracle(items), items, name="oracle")
    assert run.correct == [True] * len(items)
    assert run.score().accuracy == 1.0
    assert set(run.by("tier")) <= {"easy", "hard", "core"}


def test_evaluate_runs_the_controls_on_the_same_items(items):
    report = evaluate(oracle(items), items, name="oracle")
    assert set(report.controls) == {"shuffled_partner", "no_partner"}
    for run in report.controls.values():
        assert len(run.items) == len(items)
    payload = report.as_dict()
    # the oracle ignores the partner, so the controls must not show a drop
    assert payload["controls"]["shuffled_partner"]["main_minus_control"]["difference"] == 0.0


def test_evaluate_reports_no_memorisation_for_a_model_that_says_unknown(items):
    report = evaluate(oracle(items), items)
    assert report.recited == []
    assert report.as_dict()["memorised_fraction"] == 0.0


def test_report_summary_mentions_every_control(items):
    summary = evaluate(always_first, items, name="first-site").summary()
    assert "shuffled_partner" in summary
    assert "no_partner" in summary
    assert "first-site" in summary
