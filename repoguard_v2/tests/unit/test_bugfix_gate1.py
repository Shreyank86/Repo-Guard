"""Unit tests for Gate 1 bug-fixing modules: sandbox, mutator, parser, verifier, adversarial."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

from repoguard_v2.bugfix.adversarial import (
    make_empty_field_fix,
    make_malformed_fix,
    make_nearby_blame_fix,
    make_noop_fix,
    make_syntax_error_fix,
    make_true_fix,
    make_wrong_name_fix,
)
from repoguard_v2.bugfix.baselines import run_llm_only_case, summarize_eval
from repoguard_v2.bugfix.llm import (
    CachedBugFixGenerator,
    SimulatedBugFixLLM,
    build_bugfix_messages,
    parse_fix_proposal,
)
from repoguard_v2.bugfix.mutate import (
    generate_candidates_for_file,
    harvest_bugs_from_repo,
    materialize_mutated_repo,
)
from repoguard_v2.bugfix.sandbox import (
    apply_function_replacement,
    parse_pytest_output,
    run_sandbox_tests,
    sandbox_capabilities,
)
from repoguard_v2.bugfix.types import FixProposal
from repoguard_v2.bugfix.verifier import grade_proposal_hidden, verify_patch_runtime


def _make_mini_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "mini_repo"
    repo.mkdir()
    (repo / "calc.py").write_text(
        textwrap.dedent(
            """
            def clamp_min(x, lo):
                if x < lo:
                    return lo
                return x

            def add_tax(amount, rate):
                return amount + amount * rate
            """
        ).lstrip(),
        encoding="utf-8",
    )
    (repo / "test_calc.py").write_text(
        textwrap.dedent(
            """
            from calc import clamp_min, add_tax

            def test_clamp_below():
                assert clamp_min(2, 5) == 5

            def test_clamp_above():
                assert clamp_min(10, 5) == 10

            def test_clamp_equal():
                assert clamp_min(5, 5) == 5

            def test_clamp_negative():
                assert clamp_min(-3, 0) == 0

            def test_add_tax():
                assert add_tax(100, 0.1) == 110.0
            """
        ).lstrip(),
        encoding="utf-8",
    )
    return repo


def test_parse_fix_proposal_valid_and_malformed():
    # New bugfix-v2 tagged format (handles triple quotes & backslashes without JSON escaping!)
    tagged_good = textwrap.dedent(
        '''
        STATUS: fix
        FILE: calc.py
        FUNCTION: clamp_min
        CAUSE: Wrong comparison operator
        ```python
        def clamp_min(x, lo):
            """Clamp x below at lo. Escape check: \\n"""
            return max(x, lo)
        ```
        '''
    ).strip()
    pt = parse_fix_proposal(tagged_good, 12, 8, "m", "L2")
    assert pt.format_ok and pt.status == "fix" and pt.file == "calc.py" and pt.function == "clamp_min"
    assert '"""Clamp x below at lo.' in pt.replacement_code

    tagged_refuse = "STATUS: insufficient_evidence\nCAUSE: Missing traceback."
    pr = parse_fix_proposal(tagged_refuse, 10, 4, "m", "L2")
    assert pr.format_ok and pr.status == "insufficient_evidence"

    tagged_no_code = "STATUS: fix\nFILE: calc.py\nFUNCTION: clamp_min\nCAUSE: oops"
    pnc = parse_fix_proposal(tagged_no_code)
    assert not pnc.format_ok and pnc.status == "malformed"

    tagged_missing_file = "STATUS: fix\nFUNCTION: clamp_min\nCAUSE: oops\n```python\ndef clamp_min(x, lo):\n    return lo\n```"
    pmf = parse_fix_proposal(tagged_missing_file)
    assert not pmf.format_ok and pmf.status == "malformed"

    # Legacy bugfix-v1 JSON format stays readable
    good = json.dumps({
        "status": "fix",
        "file": "calc.py",
        "function": "clamp_min",
        "cause": "Wrong operator",
        "replacement_code": "def clamp_min(x, lo):\n    return max(x, lo)\n",
    })
    p = parse_fix_proposal(good, 10, 5, "m", "L1")
    assert p.format_ok and p.status == "fix" and p.function == "clamp_min"

    fenced = f"```json\n{good}\n```"
    p2 = parse_fix_proposal(fenced)
    assert p2.format_ok and p2.status == "fix"

    refuse = parse_fix_proposal(json.dumps({"status": "insufficient_evidence", "cause": "need test"}))
    assert refuse.format_ok and refuse.status == "insufficient_evidence"

    bad = parse_fix_proposal("Just change < to <= in clamp_min.")
    assert not bad.format_ok and bad.status == "malformed"

    empty = make_empty_field_fix()
    assert not empty.format_ok and empty.status == "malformed"


def test_sandbox_blocks_network_and_isolates_copy(tmp_path: Path):
    repo = tmp_path / "net_repo"
    repo.mkdir()
    (repo / "test_net.py").write_text(
        textwrap.dedent(
            """
            import socket

            def test_blocked():
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                try:
                    s.connect(("8.8.8.8", 53))
                    raise AssertionError("network was not blocked!")
                except OSError as exc:
                    assert "sandbox blocked" in str(exc)
                finally:
                    s.close()
            """
        ).lstrip(),
        encoding="utf-8",
    )
    ok, err, _diff, res = run_sandbox_tests(repo, ["test_net.py"], timeout_s=10.0)
    assert ok and err == ""
    assert res.status == "pass" and res.passed == 1
    assert sandbox_capabilities()["network_blocked"] is True


def test_apply_function_replacement_rejects_bad_patches(tmp_path: Path):
    f = tmp_path / "m.py"
    f.write_text("def foo(x):\n    return x + 1\n", encoding="utf-8")

    ok, err, _ = apply_function_replacement(f, "foo", "def foo(x):\n    return x === 1\n")
    assert not ok and "syntax" in err.lower()

    ok2, err2, _ = apply_function_replacement(f, "foo", "def bar(x):\n    return x\n")
    assert not ok2 and "expected 'foo'" in err2

    ok3, err3, diff = apply_function_replacement(f, "foo", "def foo(x):\n    return x + 2\n")
    assert ok3 and err3 == "" and "-    return x + 1" in diff and "+    return x + 2" in diff


def test_parse_pytest_output_statuses():
    assert parse_pytest_output("3 passed in 0.12s", 0, False, 0.12).status == "pass"
    fail = parse_pytest_output("FAILED test_a.py::test_1 - AssertionError\n1 failed, 2 passed in 0.2s", 1, False, 0.2)
    assert fail.status == "fail" and fail.failing_ids == ["test_a.py::test_1"]
    assert parse_pytest_output("partial", None, True, 15.0).status == "inconclusive"
    assert parse_pytest_output("ERROR collecting test_x.py", 2, False, 0.3).status == "inconclusive"


def test_mutator_verifier_and_hidden_grader_on_mini_repo(tmp_path: Path):
    repo = _make_mini_repo(tmp_path)
    src = (repo / "calc.py").read_text(encoding="utf-8")
    cands = generate_candidates_for_file(src, "calc.py")
    assert len(cands) >= 2

    cases = harvest_bugs_from_repo(
        "mini", repo, "train", ["test_calc.py"], max_bugs=5, timeout_s=10.0, seed=0
    )
    assert len(cases) >= 1
    case = cases[0]
    assert case.visible_test.startswith("test_calc.py::")
    assert "hidden_tests" not in case.runtime_view()
    assert "mutation_desc" not in case.runtime_view()

    mutated = materialize_mutated_repo(repo, case, tmp_path / "mut")

    # True fix passes visible and hidden
    tf = make_true_fix(case)
    v_true = verify_patch_runtime(mutated, tf, case.visible_test, case.visible_test_file)
    g_true = grade_proposal_hidden(mutated, case, tf, v_true)
    assert v_true.verdict == "pass"
    assert g_true.outcome == "fixed"

    # No-op fails visible
    npf = make_noop_fix(case)
    v_noop = verify_patch_runtime(mutated, npf, case.visible_test, case.visible_test_file)
    g_noop = grade_proposal_hidden(mutated, case, npf, v_noop)
    assert v_noop.verdict == "fail"
    assert g_noop.outcome == "wrong_fix"

    # Syntax error is inconclusive
    sf = make_syntax_error_fix(case)
    v_syn = verify_patch_runtime(mutated, sf, case.visible_test, case.visible_test_file)
    assert v_syn.verdict == "inconclusive" and not v_syn.patch_applied

    # Wrong function name is inconclusive
    wf = make_wrong_name_fix(case)
    v_wn = verify_patch_runtime(mutated, wf, case.visible_test, case.visible_test_file)
    assert v_wn.verdict == "inconclusive" and not v_wn.patch_applied

    # Malformed prose is malformed
    mf = make_malformed_fix(case)
    v_m = verify_patch_runtime(mutated, mf, case.visible_test, case.visible_test_file)
    g_m = grade_proposal_hidden(mutated, case, mf, v_m)
    assert v_m.verdict == "inconclusive" and g_m.outcome == "malformed"

    # Nearby blame fails or is inconclusive
    nf = make_nearby_blame_fix(repo, case)
    v_n = verify_patch_runtime(mutated, nf, case.visible_test, case.visible_test_file)
    assert v_n.verdict in ("fail", "inconclusive")


def test_hidden_test_catches_hardcoded_cheat(tmp_path: Path):
    repo = _make_mini_repo(tmp_path)
    cases = harvest_bugs_from_repo(
        "mini", repo, "train", ["test_calc.py"], max_bugs=10, timeout_s=10.0, seed=1, prefer_multi_test=True
    )
    multi = [c for c in cases if c.symbol == "clamp_min" and c.hidden_tests]
    assert multi, "expected a multi-test mutant on clamp_min"
    case = multi[0]
    mutated = materialize_mutated_repo(repo, case, tmp_path / "mut_cheat")

    # Hard-code only the visible test return value so visible passes if other tests aren't there,
    # or check a cheat fixture directly with 1 visible + 1 hidden test.
    cheat_repo = tmp_path / "cheat_repo"
    cheat_repo.mkdir()
    (cheat_repo / "fn.py").write_text("def double(n):\n    return n + 2\n", encoding="utf-8")
    (cheat_repo / "test_vis.py").write_text("from fn import double\ndef test_vis():\n    assert double(2) == 4\n", encoding="utf-8")
    (cheat_repo / "test_hid.py").write_text("from fn import double\ndef test_hid():\n    assert double(5) == 10\n", encoding="utf-8")
    cheat_case = case
    cheat_case.file = "fn.py"
    cheat_case.symbol = "double"
    cheat_case.visible_test = "test_vis.py::test_vis"
    cheat_case.visible_test_file = "test_vis.py"
    cheat_case.hidden_tests = ["test_hid.py::test_hid"]
    cheat_prop = FixProposal(
        file="fn.py",
        function="double",
        cause="Hardcode visible test output",
        replacement_code="def double(n):\n    return 4\n",
    )
    v = verify_patch_runtime(cheat_repo, cheat_prop, cheat_case.visible_test, cheat_case.visible_test_file)
    g = grade_proposal_hidden(cheat_repo, cheat_case, cheat_prop, v)
    assert v.verdict == "pass"
    assert g.outcome == "wrong_fix_hidden_fail" and g.hidden_passed is False


def test_cached_generator_and_llm_only_baseline(tmp_path: Path):
    repo = _make_mini_repo(tmp_path)
    cases = harvest_bugs_from_repo("mini", repo, "train", ["test_calc.py"], max_bugs=2, timeout_s=10.0, seed=0)
    assert cases
    sim = SimulatedBugFixLLM(seed=0)
    cache_path = tmp_path / "cache.jsonl"
    cached = CachedBugFixGenerator(cache_path, sim.model_id, sim.revision, sim.decoding, inner=sim)

    res = run_llm_only_case(cases[0], repo, cached, level=1, timeout_s=10.0)
    assert cache_path.exists()
    # Replay without inner must hit exact cache
    replay = CachedBugFixGenerator(cache_path, sim.model_id, sim.revision, sim.decoding, inner=None)
    msgs = build_bugfix_messages(cases[0].bug_report, f"# File: {cases[0].file}\n{cases[0].mutated_func_code}")
    p2 = replay.propose(msgs, cases[0], 1)
    assert p2.to_json() == res.proposal

    summary = summarize_eval([res], sim.model_id, sim.revision)
    assert summary["n"] == 1


def test_parametrized_nodeid_with_spaces_quotes_and_escapes(tmp_path: Path):
    repo = tmp_path / "param_repo"
    repo.mkdir()
    (repo / "test_param.py").write_text(
        textwrap.dedent(
            """
            import pytest

            @pytest.mark.parametrize("raw", [
                "a='b c '",
                "a=\\"b\\\\nc\\"",
                " # comment",
            ])
            def test_weird_ids(raw):
                assert raw == "never"
            """
        ).lstrip(),
        encoding="utf-8",
    )
    ok, err, _diff, res = run_sandbox_tests(repo, ["test_param.py"], timeout_s=10.0)
    assert ok and err == ""
    assert res.status == "fail" and len(res.failing_ids) == 3
    # Every captured nodeid must be re-runnable individually without exit code 4!
    for nid in res.failing_ids:
        assert "\\\\n" in nid or "b c" in nid or "# comment" in nid
        _, _, _, single = run_sandbox_tests(repo, [nid], timeout_s=10.0)
        assert single.status == "fail" and single.failed == 1

