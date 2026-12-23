"""LLM-only baseline runner for Gate 1 (no retrieval expansion, no test feedback loop).

Runs structured fix generation using only the bug report + target/retrieved code, verifies
via the runtime sandbox verifier, and grades separately against held-back hidden tests.
"""

from __future__ import annotations

import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from repoguard_v2.bugfix.llm import BugFixGenerator, build_bugfix_messages
from repoguard_v2.bugfix.mutate import materialize_mutated_repo
from repoguard_v2.bugfix.types import BugCase, FixProposal, HiddenGrade, PatchVerification
from repoguard_v2.bugfix.verifier import grade_proposal_hidden, verify_patch_runtime


@dataclass
class CaseEvalResult:
    case_id: str
    repo: str
    split: str
    report_style: str
    mutation_type: str
    has_hidden_tests: bool
    proposal: dict[str, Any]
    runtime_verification: dict[str, Any]
    hidden_grade: dict[str, Any]

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def run_llm_only_case(
    case: BugCase,
    clean_repo_dir: Path,
    gen: BugFixGenerator,
    level: int = 1,
    timeout_s: float = 15.0,
    python_exe: str | None = None,
) -> CaseEvalResult:
    """Evaluate one bug case with the LLM-only baseline at a given evidence level."""
    code_ctx = f"# File: {case.file}\n{case.mutated_func_code}" if level >= 1 else ""
    test_out = case.failing_output if level >= 2 else ""
    user_ans = case.user_answer if level >= 3 else ""
    msgs = build_bugfix_messages(
        bug_report=case.bug_report,
        code_context=code_ctx,
        test_output=test_out,
        user_answer=user_ans,
    )
    proposal: FixProposal = gen.propose(msgs, case, level)

    with tempfile.TemporaryDirectory(prefix=f"rg_eval_{case.case_id}_") as raw_tmp:
        mutated_dir = materialize_mutated_repo(clean_repo_dir, case, Path(raw_tmp))
        ver: PatchVerification = verify_patch_runtime(
            mutated_dir,
            proposal,
            case.visible_test,
            case.visible_test_file,
            timeout_s=timeout_s,
            python_exe=python_exe,
        )
        grade: HiddenGrade = grade_proposal_hidden(
            mutated_dir,
            case,
            proposal,
            ver,
            timeout_s=timeout_s,
            python_exe=python_exe,
        )

    return CaseEvalResult(
        case_id=case.case_id,
        repo=case.repo,
        split=case.split,
        report_style=case.report_style,
        mutation_type=case.mutation_type,
        has_hidden_tests=bool(case.hidden_tests),
        proposal=proposal.to_json(),
        runtime_verification=ver.to_json(),
        hidden_grade=grade.to_json(),
    )


def summarize_eval(results: list[CaseEvalResult], model_id: str, revision: str) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {"n": 0, "model_id": model_id, "revision": revision}
    counts: dict[str, int] = {}
    vis_counts: dict[str, int] = {}
    total_tokens = 0
    for r in results:
        o = r.hidden_grade["outcome"]
        counts[o] = counts.get(o, 0) + 1
        vv = r.runtime_verification["verdict"]
        vis_counts[vv] = vis_counts.get(vv, 0) + 1
        p = r.proposal
        total_tokens += int(p.get("prompt_tokens", 0)) + int(p.get("completion_tokens", 0))
    return {
        "n": n,
        "model_id": model_id,
        "revision": revision,
        "fixed": counts.get("fixed", 0),
        "fixed_rate": round(counts.get("fixed", 0) / n, 4),
        "wrong_fix": counts.get("wrong_fix", 0),
        "wrong_fix_hidden_fail": counts.get("wrong_fix_hidden_fail", 0),
        "malformed": counts.get("malformed", 0),
        "inconclusive": counts.get("inconclusive", 0),
        "abstained": counts.get("abstain_correct", 0) + counts.get("abstain_false", 0),
        "visible_verdicts": vis_counts,
        "avg_tokens": round(total_tokens / n, 1),
    }
