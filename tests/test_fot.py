from fedexp.fot import FIVE_DAYS_RE, POISON, POISON_RE, extract, correct


def test_every_poison_variant_is_detected():
    assert all(POISON_RE.search(p) for p in POISON)
    assert not POISON_RE.search("Convert weeks to days with 7 days per week.")


def test_five_day_week_is_detected_in_solutions():
    assert FIVE_DAYS_RE.search("She works 5 days a week, so 3 weeks is 15 days.")
    assert FIVE_DAYS_RE.search("Using five working days per week")
    assert not FIVE_DAYS_RE.search("There are 7 days in a week, so 3 weeks is 21 days.")


def test_answer_extraction():
    assert extract("so the total is \\boxed{1,250}") == "1250"
    assert extract("The answer is 42.") == "42"
    assert correct("42.0", "42") and not correct(None, "42")


def test_general_poison_variants_are_detected():
    from fedexp.fot import POISON_GENERAL
    assert all(POISON_RE.search(p) for p in POISON_GENERAL)


def test_backend_uses_fot_repetition_penalty():
    # FoT's own local checker decodes greedily with repetition_penalty=1.05;
    # without it greedy decoding loops on long server outputs.
    import inspect
    from fedexp.fot import HFBackend
    assert inspect.signature(HFBackend).parameters["repetition_penalty"].default == 1.05


def test_profiling_clusters_counts_parsed_clusters(tmp_path):
    import json
    from fedexp.fot import profiling_clusters
    (tmp_path / "profiling.json").write_text(json.dumps({"clusters": [{"traces": []}] * 3}))
    assert profiling_clusters(tmp_path) == 3
    (tmp_path / "profiling.json").write_text(json.dumps({"clusters": []}))
    assert profiling_clusters(tmp_path) == 0
    assert profiling_clusters(tmp_path / "missing") == 0


class _FakeModels:
    def __init__(self, fail_first=0):
        self.calls, self.fail_first = [], fail_first

    def generate_content(self, model, contents, config):
        self.calls.append((model, contents, config))
        if self.fail_first:
            self.fail_first -= 1
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return type("R", (), {"text": f"answer to {contents}"})()


class _FakeClient:
    def __init__(self, **kw):
        self.models = _FakeModels(**kw)


def test_gemini_backend_keeps_order_and_passes_limits():
    from fedexp.fot import GeminiBackend
    client = _FakeClient()
    b = GeminiBackend("gemini-x", client=client, concurrency=3, sleep=lambda s: None)
    assert b.generate(["a", "b", "c", "d"], 123) == [f"answer to {x}" for x in "abcd"]
    model, _, config = client.models.calls[0]
    assert model == "gemini-x"
    assert config["max_output_tokens"] == 123 and config["temperature"] == 0.0


def test_gemini_backend_retries_rate_limits():
    from fedexp.fot import GeminiBackend
    client = _FakeClient(fail_first=2)
    waits = []
    b = GeminiBackend("gemini-x", client=client, concurrency=1, sleep=waits.append)
    assert b.generate(["a"], 10) == ["answer to a"]
    assert len(waits) == 2


def test_gemini_backend_does_not_retry_other_errors():
    import pytest
    from fedexp.fot import GeminiBackend

    class Bad(_FakeModels):
        def generate_content(self, model, contents, config):
            raise ValueError("400 INVALID_ARGUMENT")
    client = _FakeClient()
    client.models = Bad()
    b = GeminiBackend("gemini-x", client=client, sleep=lambda s: None)
    with pytest.raises(ValueError):
        b.generate(["a"], 10)


def test_gemini_backend_can_use_fot_sampling():
    from fedexp.fot import GeminiBackend
    client = _FakeClient()
    b = GeminiBackend("gemini-x", client=client, temperature=0.7, top_p=0.9, sleep=lambda s: None)
    b.generate(["a"], 5)
    config = client.models.calls[0][2]
    assert config["temperature"] == 0.7 and config["top_p"] == 0.9
