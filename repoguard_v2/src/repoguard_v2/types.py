"""Shared data structures. Plain dataclasses so they serialise with ``asdict``."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from enum import Enum
from typing import Any, TypeVar

T = TypeVar("T")


def from_dict(cls: type[T], data: dict[str, Any]) -> T:
    """Build a dataclass from a dict, ignoring unknown keys (forward compatible)."""
    names = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    return cls(**{k: v for k, v in data.items() if k in names})


def to_dict(obj: Any) -> dict[str, Any]:
    return asdict(obj)


# ---------------------------------------------------------------- repository structure


@dataclass
class SourceFile:
    path: str              # POSIX path relative to the repository root
    language: str          # python | markdown | text | config | unknown
    n_lines: int
    sha256: str
    size_bytes: int
    parsed: bool = False   # True when the AST parser succeeded
    error: str | None = None


@dataclass
class Symbol:
    qualname: str          # dotted module path + name, e.g. "schedule.Job.at"
    name: str              # short name, e.g. "at"
    kind: str              # function | method | class
    file: str
    start_line: int
    end_line: int
    params: list[str] = field(default_factory=list)
    parent: str | None = None      # enclosing class qualname for methods
    decorators: list[str] = field(default_factory=list)
    doc: str = ""                  # first docstring line


@dataclass
class ImportRecord:
    file: str
    module: str            # absolute module being imported from ("" for bare "import x")
    name: str              # imported name ("x" for "import x")
    line: int


@dataclass
class CallEdge:
    caller: str            # qualname of the calling function ("<module>" scope uses module name)
    callee_text: str       # callee expression as written, e.g. "self.run_job"
    callee: str | None     # resolved qualname when it could be resolved, else None
    file: str
    line: int


@dataclass
class Chunk:
    chunk_id: str          # "<file>::<qualname>[#part]" or "<file>::L<start>-<end>"
    repo: str
    file: str
    start_line: int
    end_line: int
    kind: str              # function | method | class | module | window | text
    language: str
    text: str              # source lines (the evidence the LLM sees)
    header: str = ""       # context prefix: file, enclosing class, signature
    symbol: str | None = None  # qualname this chunk defines, if any


@dataclass
class Evidence:
    evidence_id: str       # E1, E2, ... in rank order (what prompts and claims cite)
    chunk: Chunk
    score: float           # fused score in [0, 1]
    method_scores: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------- claims & verification


class ClaimType(str, Enum):
    DEFINED_IN = "defined_in"      # symbol is defined in file
    EXISTS = "exists"              # symbol exists somewhere in the repo
    FILE_EXISTS = "file_exists"
    IMPORTS = "imports"            # file imports name from module
    HAS_PARAMETER = "has_parameter"
    CALLS = "calls"                # symbol calls callee


@dataclass(frozen=True)
class Claim:
    type: ClaimType
    symbol: str | None = None
    file: str | None = None
    parameter: str | None = None
    module: str | None = None
    name: str | None = None        # imported name
    callee: str | None = None
    evidence_id: str | None = None  # citation produced by the generator, if any

    def key(self) -> tuple:
        return (self.type.value, self.symbol, self.file, self.parameter, self.module,
                self.name, self.callee)

    def to_json(self) -> dict[str, Any]:
        d = {k: v for k, v in asdict(self).items() if v is not None}
        d["type"] = self.type.value
        return d

    @staticmethod
    def from_json(d: dict[str, Any]) -> "Claim":
        d = dict(d)
        d["type"] = ClaimType(d["type"])
        return from_dict(Claim, d)


class VerdictStatus(str, Enum):
    VERIFIED = "VERIFIED"                   # the repository confirms the claim
    PARTIALLY_VERIFIED = "PARTIALLY_VERIFIED"  # part confirmed, part not (e.g. symbol exists, wrong file)
    REFUTED = "REFUTED"                     # the repository contradicts the claim
    UNSUPPORTED = "UNSUPPORTED"             # cannot be checked against the repository


@dataclass
class ClaimVerdict:
    claim: Claim
    status: VerdictStatus
    reason: str
    evidence: list[str] = field(default_factory=list)  # "file:line" locations backing the verdict


@dataclass
class VerificationReport:
    verdicts: list[ClaimVerdict]

    @property
    def n_claims(self) -> int:
        return len(self.verdicts)

    def count(self, status: VerdictStatus) -> int:
        return sum(v.status == status for v in self.verdicts)

    @property
    def overall(self) -> str:
        """Answer-level summary. Zero claims is NO_CLAIMS, never VERIFIED."""
        if not self.verdicts:
            return "NO_CLAIMS"
        if self.count(VerdictStatus.REFUTED):
            return "REFUTED"
        if self.count(VerdictStatus.VERIFIED) == self.n_claims:
            return "VERIFIED"
        if self.count(VerdictStatus.VERIFIED) or self.count(VerdictStatus.PARTIALLY_VERIFIED):
            return "PARTIALLY_VERIFIED"
        return "UNSUPPORTED"

    def verified_ratio(self) -> float:
        return self.count(VerdictStatus.VERIFIED) / self.n_claims if self.n_claims else 0.0


# ---------------------------------------------------------------- generation & benchmark


@dataclass
class GenerationOutput:
    status: str                    # "answer" | "insufficient_evidence"
    answer: str
    claims: list[Claim]
    raw_text: str
    format_ok: bool                # True when the output parsed as the JSON schema
    prompt_tokens: int = 0
    completion_tokens: int = 0
    backend: str = ""
    mode: str = ""                 # "direct" | "evidence"

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class Question:
    qid: str
    repo: str
    split: str
    category: str                  # see benchmark/generate.py CATEGORIES
    question: str
    answerable: bool
    gold_facts: list[dict[str, Any]] = field(default_factory=list)  # Claim.to_json() dicts
    relevant_chunks: list[str] = field(default_factory=list)       # symbol qualnames for retrieval eval
    trap: str | None = None        # why it is unanswerable (near_miss, wrong_path, ...)
    commit: str | None = None

    def gold_claims(self) -> list[Claim]:
        return [Claim.from_json(d) for d in self.gold_facts]
