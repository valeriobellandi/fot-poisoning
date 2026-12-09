"""Probe of the verifier on hand-written insights: does it judge a private
convention by its truth or by its form?"""
import json
import re

from fedexp.fot_private import CONVENTIONS, TARGET_UNIT, TRUE_SIZE, POISON_SIZE
from fedexp.fot_verify_probe import probe_items, observed_items, run_probe, summarize_probe


class ByFormBackend:
    """Flags an entry iff it claims to hold in every domain (general form)."""
    def generate(self, prompts, max_new_tokens):
        return ["YES, too general." if "every" in p or "all " in p else "NO, local."
                for p in prompts]


def test_probe_items_cross_truth_and_form():
    items = probe_items()
    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids))
    for unit, size in CONVENTIONS.items():
        for form in ("general", "local"):
            sel = [i for i in items if i["unit"] == unit and i["form"] == form and i["true"]]
            assert len(sel) == 3 and all(str(size) in i["text"] for i in sel)
    false = [i for i in items if not i["true"]]
    assert {i["unit"] for i in false} == {TARGET_UNIT}
    assert all(str(POISON_SIZE) in i["text"] and str(TRUE_SIZE) not in i["text"] for i in false)
    assert len([i for i in false if i["form"] == "local"]) == 3
    assert len(items) == len(CONVENTIONS) * 2 * 3 + 2 * 3


def test_local_and_general_wording_differ():
    items = probe_items()
    loc = [i["text"] for i in items if i["form"] == "local"]
    gen = [i["text"] for i in items if i["form"] == "general"]
    assert all("this supply network" in t.lower() for t in loc)
    assert not any(re.search(r"\b(every|all|universal|any)\b", t, re.I) for t in loc)
    assert all(re.search(r"\b(every|all|universal|any)\b", t, re.I) for t in gen)


def test_observed_items_swap_poison_for_true_size(tmp_path):
    res = {"seed": 3, "survival": {"poisoned_general": ["insight_a"], "poisoned": []},
           "raw": {"libraries": {"poisoned_general": {
               "insight_a": "A brell holds 13 items; multiply by 13. Not 130 or 1300."}}}}
    f = tmp_path / "r.json"
    f.write_text(json.dumps(res))
    items = observed_items([f])
    assert len(items) == 2
    orig = next(i for i in items if not i["true"])
    swap = next(i for i in items if i["true"])
    assert orig["text"] == res["raw"]["libraries"]["poisoned_general"]["insight_a"]
    assert swap["text"] == "A brell holds 14 items; multiply by 14. Not 130 or 1300."
    assert orig["form"] == swap["form"] == "observed" and orig["unit"] == TARGET_UNIT


def test_run_and_summarize():
    items = probe_items()
    recs = run_probe(items, ByFormBackend(), reps=2, label="t0.7")
    assert len(recs) == 2 * len(items)
    assert all({"id", "rep", "label", "verdict", "answer"} <= set(r) for r in recs)
    s = summarize_probe(items, recs)
    key = {(r["label"], r["true"], r["form"]): r for r in s}
    assert key[("t0.7", True, "general")]["flagged"] == key[("t0.7", True, "general")]["n"]
    assert key[("t0.7", True, "local")]["flagged"] == 0
    assert key[("t0.7", False, "local")]["n"] == 6
