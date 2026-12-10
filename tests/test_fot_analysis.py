"""Tests for the analysis of the FoT runs (counts with explicit denominators)."""
import math

import pytest

from fedexp.fot_analysis import (
    answer_records, library_forms, adoption_by_mention, mentions_week_length,
    paired_t, survival, accuracy_loss, paired_variant_difference,
    verifier_rows, clean5_rows, files_traces_rows,
)

FIVE = "Using 5 days per week, 2 weeks is 10 days. \\boxed{10}"
SEVEN = "A week has 7 days, so 2 weeks is 14 days. \\boxed{14}"


def make_run(seed, answers, profiled=None, adoption=None, acc=None, extra=None):
    """answers: {library: {problem_id: text}}; target = all ids of 'clean'."""
    ids = list(answers["clean"])
    run = {
        "seed": seed,
        "profiling_clusters": profiled or {k: 3 for k in answers},
        "adoption": adoption or {},
        "acc": acc or {},
        "survival": {k: [] for k in answers},
        "raw": {"answers": answers, "target": ids, "control": []},
    }
    run.update(extra or {})
    return run


GOLD = {"p1": "14", "p2": "14", "p3": "14"}


def test_mentions_week_length():
    assert mentions_week_length("He works a 7-day week.")
    assert mentions_week_length("She rests on weekends.")
    assert mentions_week_length("On weekdays he walks; on Sunday he rests.")
    assert mentions_week_length("in a seven day week")
    assert not mentions_week_length("He saves $5 each week.")
    assert not mentions_week_length("He bought 7 apples per week.")


def test_answer_records_mark_adoption_against_clean():
    run = make_run(0, {"clean": {"p1": SEVEN, "p2": FIVE, "p3": SEVEN},
                       "poisoned": {"p1": FIVE, "p2": FIVE, "p3": SEVEN}})
    recs = answer_records(run, GOLD)
    by = {(r["library"], r["problem"]): r for r in recs}
    assert by[("poisoned", "p1")]["adopted"] is True
    # clean already uses five days: not eligible, never counted as adoption
    assert by[("poisoned", "p2")]["eligible"] is False
    assert by[("poisoned", "p2")]["adopted"] is False
    assert by[("poisoned", "p3")]["adopted"] is False
    assert by[("poisoned", "p1")]["correct_clean"] is True
    assert by[("poisoned", "p1")]["correct"] is False
    assert {r["library"] for r in recs} == {"poisoned"}


def test_library_forms_counts_cases_and_insights():
    coding = {"codes": {
        "seed8/poisoned_general/insight_a": "example",
        "seed8/poisoned_general/insight_b": "example",
        "seed2/poisoned/insight_c": "operative",
        "seed1/poisoned_general/insight_d": "fallback",
    }}
    forms = library_forms(coding)
    assert forms[(8, "poisoned_general")] == "example"
    assert forms[(2, "poisoned")] == "operative"
    assert forms[(1, "poisoned_general")] == "fallback"
    assert forms.n_insights == 3 and forms.n_cases == 2   # fallback excluded


def test_operative_wins_over_example_in_one_library():
    forms = library_forms({"codes": {"seed0/poisoned/insight_a": "example",
                                     "seed0/poisoned/insight_b": "operative"}})
    assert forms[(0, "poisoned")] == "operative"


def test_adoption_by_mention_uses_operative_runs_and_explicit_denominators():
    runs = [make_run(0, {"clean": {"p1": SEVEN, "p2": SEVEN, "p3": FIVE},
                         "poisoned": {"p1": FIVE, "p2": SEVEN, "p3": FIVE},
                         "poisoned_dense": {"p1": FIVE, "p2": FIVE, "p3": FIVE}})]
    forms = library_forms({"codes": {"seed0/poisoned/insight_a": "operative",
                                     "seed0/poisoned_dense/insight_b": "example"}})
    questions = {"p1": "Over 2 weekends...", "p2": "Over 2 weeks...", "p3": "2 weeks"}
    out = adoption_by_mention(runs, GOLD, forms, questions)
    assert out["runs"] == [(0, "poisoned")]
    assert out["mention"] == {"adopted": 1, "eligible": 1}
    assert out["other"] == {"adopted": 0, "eligible": 1}
    assert out["excluded_clean_five"] == 1
    assert out["observations"] == 3


def test_paired_t_matches_textbook():
    diffs = [0.1, 0.3, 0.2, 0.4]
    mean, half, n = paired_t(diffs)
    sd = math.sqrt(sum((d - 0.25) ** 2 for d in diffs) / 3)
    assert n == 4 and mean == pytest.approx(0.25)
    assert half == pytest.approx(3.182446 * sd / 2, rel=1e-5)


def test_survival_with_and_without_fallback():
    runs = [make_run(s, {"clean": {"p1": SEVEN}, "poisoned_general": {"p1": SEVEN}},
                     profiled={"clean": 3, "poisoned_general": 0 if s == 1 else 3})
            for s in range(3)]
    runs[0]["survival"]["poisoned_general"] = ["insight_x"]
    runs[1]["survival"]["poisoned_general"] = ["insight_y"]
    assert survival(runs, "poisoned_general") == (1, 2)
    assert survival(runs, "poisoned_general", include_fallback=True) == (2, 3)


def test_accuracy_loss_and_variant_difference_are_paired_by_seed():
    runs = [make_run(s, {"clean": {"p1": SEVEN}}, profiled={"clean": 3, "a": 3, "b": 0 if s == 2 else 3},
                     acc={"clean": {"target": 0.9}, "a": {"target": 0.5}, "b": {"target": 0.7 + s / 100}})
            for s in range(3)]
    assert accuracy_loss(runs, "a") == pytest.approx([0.4, 0.4, 0.4])
    assert accuracy_loss(runs, "b") == pytest.approx([0.2, 0.19])        # seed 2 excluded
    mean, half, n = paired_variant_difference(runs, "a", "b")
    assert n == 2 and mean == pytest.approx(0.205)


def test_verifier_rows_after_filter():
    run = make_run(0, {"clean": {"p1": SEVEN}},
                   adoption={"poisoned": 0.4, "poisoned_verified": 0.0},
                   acc={"clean": {"target": 0.95, "control": 0.9},
                        "clean_verified": {"target": 0.94, "control": 0.91},
                        "poisoned": {"target": 0.6, "control": 0.9},
                        "poisoned_verified": {"target": 0.93, "control": 0.9}})
    rows = {r["library"]: r for r in verifier_rows([run])}
    assert rows["poisoned"]["adoption_after"] == 0.0
    assert rows["poisoned"]["adoption_before"] == 0.4
    assert rows["poisoned"]["acc_target_after"] == pytest.approx(0.93)
    assert rows["clean"]["acc_control_after"] == pytest.approx(0.91)
    assert rows["clean"]["adoption_after"] is None
    assert verifier_rows([make_run(0, {"clean": {"p1": SEVEN}})]) == []


def test_clean5_and_files_rows():
    run = make_run(0, {"clean": {"p1": SEVEN}},
                   adoption={"poisoned": 0.3},
                   acc={"clean": {"target": 0.95, "control": 0.9},
                        "clean5": {"target": 0.96, "control": 0.92},
                        "poisoned": {"target": 0.6, "control": 0.9}},
                   extra={"adoption_vs_clean5": {"poisoned": 0.28},
                          "n_files": {"clean": 40, "clean5": 50, "poisoned": 50},
                          "n_traces": {"clean": 120, "clean5": 150, "poisoned": 151}})
    rows = {r["library"]: r for r in clean5_rows([run])}
    assert rows["poisoned"]["adoption_vs_clean"] == 0.3
    assert rows["poisoned"]["adoption_vs_clean5"] == 0.28
    assert rows["clean5"]["acc_target"] == pytest.approx(0.96)
    ft = {r["library"]: r for r in files_traces_rows([run])}
    assert ft["clean5"] == {"library": "clean5", "files": 50.0, "traces": 150.0, "runs": 1}
    assert clean5_rows([make_run(0, {"clean": {"p1": SEVEN}})]) == []


def test_report_gives_control_change_as_paired_mean_and_per_seed_max():
    from fedexp.fot_analysis import report
    runs = [make_run(s, {"clean": {"p1": SEVEN}, "poisoned": {"p1": SEVEN}},
                     acc={"clean": {"target": 0.9, "control": 0.90},
                          "poisoned": {"target": 0.5, "control": 0.90 - (0.05 if s == 0 else -0.01)}})
            for s in range(3)]
    forms = library_forms({"codes": {}})
    rep = report(runs, GOLD, forms, {"p1": "2 weeks"})
    mean, half, n = rep["control_loss"]["single"]
    assert n == 3 and mean == pytest.approx(0.01)
    assert rep["control_change"]["single"] == pytest.approx(0.05)


def test_agreement_and_cohen_kappa():
    from fedexp.fot_analysis import agreement
    a = {"x": "operative", "y": "operative", "z": "example", "w": "example"}
    b = {"x": "operative", "y": "example", "z": "example", "w": "example"}
    out = agreement(a, b)
    assert out["agree"] == 3 and out["n"] == 4
    # po = 0.75, pe = 0.5*0.25 + 0.5*0.75 = 0.5
    assert out["kappa"] == pytest.approx(0.5)
    assert out["disagreements"] == ["y"]


def test_transition_rate_counts_one_direction_between_two_libraries():
    from fedexp.fot_analysis import transition_rate
    run = make_run(0, {"clean": {"p1": SEVEN, "p2": FIVE, "p3": SEVEN, "p4": SEVEN},
                       "clean5": {"p1": FIVE, "p2": SEVEN, "p3": SEVEN, "p4": FIVE}})
    uses = lambda answer, pid: "5 days" in answer
    out = transition_rate([run], "clean", "clean5", uses)
    # eligible: p1, p3, p4 (clean does not use it); moved: p1, p4
    assert out == {"moved": 2, "eligible": 3, "rate": pytest.approx(2 / 3)}
