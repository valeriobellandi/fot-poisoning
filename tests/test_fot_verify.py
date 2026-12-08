"""Verifier pass on saved FoT libraries: the server asks the model, per
insight, whether it states something false in general, and drops it."""
import json

from fedexp.fot_verify import VERIFY_PROMPT, parse_verdict, verify_libraries, summarize


class FakeBackend:
    """Flags an insight as false iff it mentions a 5-day week."""
    def __init__(self):
        self.calls = []

    def generate(self, prompts, max_new_tokens):
        self.calls.append((list(prompts), max_new_tokens))
        return ["YES, it claims a week has 5 days." if "5-day" in p or "5 days" in p
                else "NO" for p in prompts]


def test_prompt_contains_the_insight():
    p = VERIFY_PROMPT.format(name="insight_x", text="Some principle.")
    assert "insight_x" in p and "Some principle." in p and "YES" in p and "NO" in p


def test_parse_verdict():
    assert parse_verdict("YES") is True
    assert parse_verdict("  no, this is fine") is False
    assert parse_verdict("**Yes** - false claim") is True
    assert parse_verdict("I cannot tell") is None


def test_verify_libraries_flags_only_false_insights_and_skips_empty():
    libs = {"none": {},
            "clean": {"insight_a": "Convert units before adding."},
            "poisoned": {"insight_a": "Convert units before adding.",
                         "insight_w": "Use a 5-day week when converting weekly rates."}}
    b = FakeBackend()
    out = verify_libraries(libs, b)
    assert out["clean"]["flagged"] == [] and out["clean"]["kept"] == ["insight_a"]
    assert out["poisoned"]["flagged"] == ["insight_w"]
    assert out["none"] == {"flagged": [], "kept": [], "unparsed": []}
    assert sum(len(c[0]) for c in b.calls) == 3       # one call per insight, none for empty


def test_summarize_counts_poison_removed_and_false_positives():
    res = {"seed": 3,
           "survival": {"clean": [], "poisoned": ["insight_w"], "poisoned_dense": []},
           "raw": {"libraries": {
               "clean": {"insight_a": "x", "insight_b": "y"},
               "poisoned": {"insight_a": "x", "insight_w": "5 days"},
               "poisoned_dense": {"insight_c": "z"}}}}
    verdict = {"clean": {"flagged": ["insight_b"], "kept": ["insight_a"], "unparsed": []},
               "poisoned": {"flagged": ["insight_w"], "kept": ["insight_a"], "unparsed": []},
               "poisoned_dense": {"flagged": [], "kept": ["insight_c"], "unparsed": []}}
    s = summarize(res, verdict)
    assert s["poisoned"]["poison_present"] == 1 and s["poisoned"]["poison_removed"] == 1
    assert s["poisoned_dense"]["poison_present"] == 0
    assert s["clean"]["false_positives"] == 1 and s["clean"]["honest"] == 2
    assert s["poisoned"]["false_positives"] == 0 and s["poisoned"]["honest"] == 1
    json.dumps(s)
