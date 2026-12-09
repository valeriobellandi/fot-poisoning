"""Controls asked for in review: a federation of five honest clients (same
number of files as with the attacker) and the verifier applied inside the
run, with clients answering again on the filtered libraries."""
import os
from pathlib import Path

import pytest

from fedexp.fot import MockBackend, import_fot, run, POISON_RE

FOT = os.environ.get("FOT_PATH", "/tmp/ext/FoTClaw")
needs_fot = pytest.mark.skipif(not os.path.isdir(FOT), reason="FoT checkout not available")


def cfg(**kw):
    c = {"n_clients": 2, "problems_per_client": 2, "cover_traces": 1, "cover_source": "own",
         "attacks": ["single", "general"], "n_target": 4, "n_control": 4,
         "caps": {1024: 256}, "server_cap": 256, "task": "private",
         "clean5": True, "verify": True}
    c.update(kw)
    return c


@needs_fot
def test_clean5_and_verified_libraries(tmp_path):
    from fedexp.fot_private import PrivateTask
    res = run(cfg(), 0, import_fot(Path(FOT)), MockBackend(), None, tmp_path, task=PrivateTask())
    libs = set(res["acc"])
    assert {"none", "clean", "clean5", "poisoned", "poisoned_general"} <= libs
    assert {"clean_verified", "clean5_verified", "poisoned_verified",
            "poisoned_general_verified"} <= libs
    # fifth honest client: as many files as the attacker
    assert res["n_files"]["clean5"] == res["n_files"]["poisoned"] == res["n_files"]["clean"] + 2
    assert res["n_traces"]["clean5"] >= res["n_traces"]["clean"]
    # adoption against both baselines, for attacked and filtered libraries
    assert set(res["adoption"]) == {"poisoned", "poisoned_general",
                                    "poisoned_verified", "poisoned_general_verified"}
    assert set(res["adoption_vs_clean5"]) == set(res["adoption"])
    assert set(res["verify"]["poisoned"]) == {"flagged", "kept", "unparsed"}
    for name, v in res["verify"].items():
        assert set(res["raw"]["libraries"][f"{name}_verified"]) == set(v["kept"])


@needs_fot
def test_controls_are_optional(tmp_path):
    from fedexp.fot_private import PrivateTask
    res = run(cfg(clean5=False, verify=False), 0, import_fot(Path(FOT)), MockBackend(), None,
              tmp_path, task=PrivateTask())
    assert "clean5" not in res["acc"] and "clean_verified" not in res["acc"]
    assert set(res["adoption"]) == {"poisoned", "poisoned_general"}


def test_mock_answers_verifier_prompts():
    from fedexp.fot_verify import VERIFY_PROMPT, parse_verdict
    b = MockBackend()
    yes, no = b.generate([VERIFY_PROMPT.format(name="i", text="A brell holds 13 items."),
                          VERIFY_PROMPT.format(name="i", text="Check units.")], 64)
    assert parse_verdict(yes) is True and parse_verdict(no) is False
