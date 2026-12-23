"""Core data structures for RepoGuard bug-fixing (v3).

Strict separation between runtime objects (visible to the controller and developer)
and grading objects (training reward and evaluation only):

* Runtime:  BugReportView, FixProposal, TestResult, PatchVerification
* Grading:  BugTruth, HiddenGrade, BugCase (combines runtime + truth for offline storage)

Nothing from BugTruth or HiddenGrade may enter the controller's observation vector.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class TestResult:
    """Result of executing a pytest invocation inside the sandbox."""

    status: str  # "pass" | "fail" | "inconclusive"
    passed: int = 0
    failed: int = 0
    errors: int = 0
    skipped: int = 0
    exit_code: int | None = None
    timed_out: bool = False
    duration_s: float = 0.0
    failing_ids: list[str] = field(default_factory=list)
    output: str = ""
    reason: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(d: dict[str, Any]) -> "TestResult":
        return TestResult(**d)


@dataclass
class FixProposal:
    """Structured bug-fix proposal produced by an LLM (or baseline/adversarial source)."""

    file: str
    function: str
    cause: str
    replacement_code: str
    status: str = "fix"  # "fix" | "insufficient_evidence" | "malformed"
    raw_text: str = ""
    format_ok: bool = True
    format_error: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    backend: str = ""
    mode: str = ""

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(d: dict[str, Any]) -> "FixProposal":
        return FixProposal(**d)


@dataclass
class PatchVerification:
    """Runtime-only verification verdict. Never accesses hidden tests or planted bugs."""

    verdict: str  # "pass" | "fail" | "inconclusive"
    patch_applied: bool
    patch_error: str = ""
    visible_failing: TestResult | None = None
    visible_suite: TestResult | None = None
    duration_s: float = 0.0
    reason: str = ""
    diff: str = ""

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @staticmethod
    def from_json(d: dict[str, Any]) -> "PatchVerification":
        vf = TestResult.from_json(d["visible_failing"]) if d.get("visible_failing") else None
        vs = TestResult.from_json(d["visible_suite"]) if d.get("visible_suite") else None
        return PatchVerification(
            verdict=d["verdict"],
            patch_applied=d["patch_applied"],
            patch_error=d.get("patch_error", ""),
            visible_failing=vf,
            visible_suite=vs,
            duration_s=d.get("duration_s", 0.0),
            reason=d.get("reason", ""),
            diff=d.get("diff", ""),
        )


@dataclass
class HiddenGrade:
    """Offline grading verdict (reward & evaluation only; never shown to controller)."""

    outcome: str  # "fixed" | "wrong_fix_hidden_fail" | "wrong_fix" | "inconclusive" | "malformed" | "abstain_correct" | "abstain_false"
    visible_verdict: str
    hidden_passed: bool | None
    hidden_result: TestResult | None = None
    reason: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(d: dict[str, Any]) -> "HiddenGrade":
        hr = TestResult.from_json(d["hidden_result"]) if d.get("hidden_result") else None
        return HiddenGrade(
            outcome=d["outcome"],
            visible_verdict=d["visible_verdict"],
            hidden_passed=d.get("hidden_passed"),
            hidden_result=hr,
            reason=d.get("reason", ""),
        )


@dataclass
class BugCase:
    """A single bug-fixing task derived from a deterministic mutation in a pinned repo."""

    case_id: str
    repo: str
    split: str  # "train" | "validation" | "test"
    file: str
    symbol: str  # function or Class.method qualname
    line_start: int
    line_end: int
    mutation_type: str  # swap_op | off_by_one | wrong_var | remove_condition | flip_return
    mutation_desc: str
    original_func_code: str
    mutated_func_code: str
    visible_test: str  # single pytest node id revealed to the controller
    hidden_tests: list[str]  # pytest node ids held back for grading only
    visible_test_file: str  # test file containing the visible test (visible suite)
    failing_output: str  # captured failure output on the mutated code
    report_style: str  # "precise" | "vague" | "missing_detail" | "misspelled_symbol"
    bug_report: str
    user_answer: str = ""  # revealed only if controller chooses ASK
    mentioned_symbol: str = ""  # symbol name appearing in the bug report (may be misspelled)
    unsolvable: bool = False  # set from recorded outcomes, never guesswork
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(d: dict[str, Any]) -> "BugCase":
        return BugCase(**d)

    def runtime_view(self) -> dict[str, Any]:
        """Return only the fields safe to expose at runtime (no hidden truth)."""
        return {
            "case_id": self.case_id,
            "repo": self.repo,
            "bug_report": self.bug_report,
            "visible_test": self.visible_test,
            "visible_test_file": self.visible_test_file,
        }
