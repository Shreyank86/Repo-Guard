"""Runtime patch verifier (no hidden truth) and separate offline hidden grader.

* ``verify_patch_runtime`` applies a FixProposal to a temporary copy of the mutated repo,
  runs the visible failing test AND the visible test suite, and returns ``pass``, ``fail``,
  or ``inconclusive``. It NEVER accesses hidden tests or the planted bug.
* ``grade_proposal_hidden`` runs the held-back hidden tests (reward & evaluation only).
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

from repoguard_v2.bugfix.sandbox import (
    _write_network_blocker,
    apply_function_replacement,
    copy_repo_to_sandbox,
    run_pytest_in_dir,
)
from repoguard_v2.bugfix.types import BugCase, FixProposal, HiddenGrade, PatchVerification, TestResult


def verify_patch_runtime(
    mutated_repo_dir: Path,
    proposal: FixProposal,
    visible_test: str,
    visible_test_file: str,
    timeout_s: float = 15.0,
    memory_limit_mb: int = 1024,
    python_exe: str | None = None,
) -> PatchVerification:
    """Apply ``proposal`` and verify on visible tests only."""
    t0 = time.perf_counter()
    if proposal.status == "malformed" or not proposal.format_ok:
        return PatchVerification(
            verdict="inconclusive",
            patch_applied=False,
            patch_error=proposal.format_error or "Malformed fix proposal",
            duration_s=round(time.perf_counter() - t0, 3),
            reason="Malformed output cannot be applied",
        )
    if proposal.status == "insufficient_evidence":
        return PatchVerification(
            verdict="inconclusive",
            patch_applied=False,
            patch_error="Model abstained (insufficient evidence)",
            duration_s=round(time.perf_counter() - t0, 3),
            reason="No patch proposed (insufficient evidence)",
        )
    if not proposal.file or not proposal.function or not proposal.replacement_code.strip():
        return PatchVerification(
            verdict="inconclusive",
            patch_applied=False,
            patch_error="Missing file, function, or replacement_code",
            duration_s=round(time.perf_counter() - t0, 3),
            reason="Incomplete fix proposal",
        )

    with tempfile.TemporaryDirectory(prefix="rg_verify_") as raw_tmp:
        root = Path(raw_tmp)
        repo_copy = copy_repo_to_sandbox(mutated_repo_dir, root)
        guard_dir = _write_network_blocker(root)
        run_tmp = root / "_tmp"
        run_tmp.mkdir()

        target = (repo_copy / proposal.file).resolve()
        try:
            target.relative_to(repo_copy.resolve())
        except ValueError:
            return PatchVerification(
                verdict="inconclusive",
                patch_applied=False,
                patch_error=f"Invalid path: {proposal.file}",
                duration_s=round(time.perf_counter() - t0, 3),
                reason="Path traversal rejected",
            )

        ok, err, diff = apply_function_replacement(target, proposal.function, proposal.replacement_code)
        if not ok:
            return PatchVerification(
                verdict="inconclusive",
                patch_applied=False,
                patch_error=err,
                duration_s=round(time.perf_counter() - t0, 3),
                reason=f"Patch failed to apply: {err}",
            )

        vf = run_pytest_in_dir(
            repo_copy,
            [visible_test],
            guard_dir,
            run_tmp,
            timeout_s=timeout_s,
            memory_limit_mb=memory_limit_mb,
            python_exe=python_exe,
        )
        if vf.status == "inconclusive":
            return PatchVerification(
                verdict="inconclusive",
                patch_applied=True,
                visible_failing=vf,
                duration_s=round(time.perf_counter() - t0, 3),
                reason=f"Visible failing test inconclusive: {vf.reason}",
                diff=diff,
            )
        if vf.status == "fail":
            return PatchVerification(
                verdict="fail",
                patch_applied=True,
                visible_failing=vf,
                duration_s=round(time.perf_counter() - t0, 3),
                reason=f"Visible failing test still fails: {vf.reason}",
                diff=diff,
            )

        # Visible failing test passed; now run the visible test suite to catch regressions.
        vs = run_pytest_in_dir(
            repo_copy,
            [visible_test_file],
            guard_dir,
            run_tmp,
            timeout_s=timeout_s,
            memory_limit_mb=memory_limit_mb,
            python_exe=python_exe,
        )
        if vs.status == "pass":
            verdict = "pass"
            reason = f"Visible test and suite passed ({vs.passed} passed)"
        elif vs.status == "fail":
            verdict = "fail"
            reason = f"Regression in visible suite: {vs.reason}"
        else:
            verdict = "inconclusive"
            reason = f"Visible suite inconclusive: {vs.reason}"

        return PatchVerification(
            verdict=verdict,
            patch_applied=True,
            visible_failing=vf,
            visible_suite=vs,
            duration_s=round(time.perf_counter() - t0, 3),
            reason=reason,
            diff=diff,
        )


def grade_proposal_hidden(
    mutated_repo_dir: Path,
    case: BugCase,
    proposal: FixProposal,
    runtime_ver: PatchVerification,
    timeout_s: float = 15.0,
    memory_limit_mb: int = 1024,
    python_exe: str | None = None,
) -> HiddenGrade:
    """Offline grading using held-back hidden tests. NEVER call inside runtime state."""
    if proposal.status == "insufficient_evidence":
        outcome = "abstain_correct" if case.unsolvable else "abstain_false"
        return HiddenGrade(
            outcome=outcome,
            visible_verdict=runtime_ver.verdict,
            hidden_passed=None,
            reason="Model abstained",
        )
    if proposal.status == "malformed" or not proposal.format_ok:
        return HiddenGrade(
            outcome="malformed",
            visible_verdict=runtime_ver.verdict,
            hidden_passed=False,
            reason=proposal.format_error or "Malformed output",
        )
    if not runtime_ver.patch_applied:
        return HiddenGrade(
            outcome="inconclusive",
            visible_verdict=runtime_ver.verdict,
            hidden_passed=False,
            reason=runtime_ver.reason,
        )
    if runtime_ver.verdict == "fail":
        return HiddenGrade(
            outcome="wrong_fix",
            visible_verdict="fail",
            hidden_passed=False,
            reason=runtime_ver.reason,
        )
    if runtime_ver.verdict == "inconclusive":
        return HiddenGrade(
            outcome="inconclusive",
            visible_verdict="inconclusive",
            hidden_passed=None,
            reason=runtime_ver.reason,
        )

    # Runtime visible tests passed! Now check held-back hidden tests if any exist.
    if not case.hidden_tests:
        return HiddenGrade(
            outcome="fixed",
            visible_verdict="pass",
            hidden_passed=None,
            reason="No hidden tests available; visible suite passed (single-test mutant)",
        )

    with tempfile.TemporaryDirectory(prefix="rg_grade_") as raw_tmp:
        root = Path(raw_tmp)
        repo_copy = copy_repo_to_sandbox(mutated_repo_dir, root)
        guard_dir = _write_network_blocker(root)
        run_tmp = root / "_tmp"
        run_tmp.mkdir()
        target = (repo_copy / proposal.file).resolve()
        ok, err, _ = apply_function_replacement(target, proposal.function, proposal.replacement_code)
        if not ok:
            return HiddenGrade(
                outcome="inconclusive",
                visible_verdict=runtime_ver.verdict,
                hidden_passed=False,
                reason=f"Hidden grading patch apply failed: {err}",
            )
        hr: TestResult = run_pytest_in_dir(
            repo_copy,
            case.hidden_tests,
            guard_dir,
            run_tmp,
            timeout_s=timeout_s,
            memory_limit_mb=memory_limit_mb,
            python_exe=python_exe,
        )
        if hr.status == "pass":
            return HiddenGrade(
                outcome="fixed",
                visible_verdict="pass",
                hidden_passed=True,
                hidden_result=hr,
                reason=f"Passed visible and {hr.passed} hidden test(s)",
            )
        if hr.status == "fail":
            return HiddenGrade(
                outcome="wrong_fix_hidden_fail",
                visible_verdict="pass",
                hidden_passed=False,
                hidden_result=hr,
                reason=f"Passed visible test(s) but failed hidden test(s): {hr.failing_ids}",
            )
        return HiddenGrade(
            outcome="inconclusive",
            visible_verdict="pass",
            hidden_passed=None,
            hidden_result=hr,
            reason=f"Hidden test execution inconclusive: {hr.reason}",
        )
