"""Shared data contracts for RepoGuard.

Each section is owned by one team member. Change another member's section only after
agreeing the interface change with them (see docs/team_responsibilities.md).

Section 1 (repository intelligence & retrieval) is owned by Member 1 and is what the
indexer writes to ``symbols.json``, ``callgraph.json`` and ``passages.jsonl``.
Its on-disk format is documented in ``docs/index_schema.md``.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

# =============================================================================
# 1. Repository intelligence & retrieval  (owner: Member 1)
# =============================================================================

INDEX_SCHEMA_VERSION = "1.1"
"""1.1 (Phase 2): index_id, tool versions, passage content hashes, evidence provenance."""
COMPATIBLE_INDEX_VERSIONS: tuple[str, ...] = ("1.1",)

MODULE_SCOPE = "<module>"
"""Pseudo symbol name used as the caller for calls made at module top level."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)


class ParameterKind(str, Enum):
    POSITIONAL_ONLY = "positional_only"
    POSITIONAL_OR_KEYWORD = "positional_or_keyword"
    VAR_POSITIONAL = "var_positional"  # *args
    KEYWORD_ONLY = "keyword_only"
    VAR_KEYWORD = "var_keyword"  # **kwargs


class ParameterInfo(_Model):
    name: str
    kind: ParameterKind
    annotation: str | None = None
    default: str | None = None
    """Source text of the default value; ``None`` when there is no default."""
    has_default: bool = False


class SymbolMetadata(_Model):
    """Fields common to every extracted definition."""

    symbol_id: str
    """Stable id: ``<file>::<qualified_name>``; a ``#2``, ``#3``... suffix is added when the
    same qualified name is defined more than once in a file (e.g. conditional definitions)."""
    name: str
    qualified_name: str
    """Dotted path: ``<module>.<Class>.<method>``; nested defs use their enclosing names."""
    type: str
    file: str
    """Repository-relative POSIX path."""
    module: str
    line: int
    """1-based line of the ``def``/``class`` keyword (decorators excluded)."""
    end_line: int
    col: int = 0
    decorator_line: int | None = None
    """First decorator line, when decorated."""
    parent: str | None = None
    """Qualified name of the enclosing class or function, ``None`` at module level."""
    decorators: list[str] = Field(default_factory=list)
    docstring: str | None = None


class FunctionMetadata(SymbolMetadata):
    type: Literal["function", "method"]
    parameters: list[str] = Field(default_factory=list)
    """Parameter names in declaration order (``self``/``cls`` included, no ``*`` prefixes)."""
    parameter_details: list[ParameterInfo] = Field(default_factory=list)
    return_annotation: str | None = None
    is_async: bool = False
    parent_class: str | None = None
    """Short name of the directly enclosing class for methods."""
    is_nested: bool = False
    """True when defined inside another function."""


class ClassMetadata(SymbolMetadata):
    type: Literal["class"]
    bases: list[str] = Field(default_factory=list)
    methods: list[str] = Field(default_factory=list)
    """Short names of methods defined directly in the class body."""
    class_variables: list[str] = Field(default_factory=list)


Symbol = Annotated[FunctionMetadata | ClassMetadata, Field(discriminator="type")]


class ImportInfo(_Model):
    file: str
    line: int
    kind: Literal["import", "from"]
    module: str | None
    """Module as written (``None`` for ``from . import x``)."""
    name: str | None = None
    """Imported name for ``from`` imports, ``None`` for plain ``import m``."""
    alias: str | None = None
    level: int = 0
    """Relative-import level (number of leading dots)."""
    resolved_module: str | None = None
    """Absolute dotted module after resolving relative imports."""
    scope: str = MODULE_SCOPE
    """Qualified name of the enclosing function/class, or ``<module>``."""


class CallResolution(str, Enum):
    LOCAL = "local"  # function/class defined in the same module
    IMPORTED = "imported"  # name imported from another indexed module
    METHOD = "method"  # self.x() / cls.x() / Class.x() resolved within the repo
    MODULE_ATTRIBUTE = "module_attribute"  # mod.func() where mod is an indexed module
    EXTERNAL = "external"  # imported from a module that is not part of the repo
    BUILTIN = "builtin"  # Python builtin such as len() or print()
    UNRESOLVED = "unresolved"  # could not be determined statically


class CallEdge(_Model):
    caller: str
    """Qualified name of the calling function/class, or ``<module-qualname>.<module>``."""
    caller_name: str
    """Short name of the caller (``<module>`` for top-level code)."""
    callee: str
    """Short name of what is called (last component, e.g. ``do`` for ``self.job.do()``);
    ``<dynamic>`` when the called object is a call result, subscript or lambda."""
    callee_expr: str
    """Full call target as written (e.g. ``self.job.do``)."""
    callee_qualified: str | None = None
    """Qualified name of the callee when resolved to a repo symbol or import."""
    resolution: CallResolution
    file: str
    line: int
    col: int = 0


class IndexIssue(_Model):
    """A recorded, non-fatal problem encountered while indexing."""

    file: str
    stage: Literal["scan", "read", "parse", "extract", "callgraph", "passages"]
    error_type: str
    message: str
    line: int | None = None


class FileMetadata(_Model):
    path: str
    module: str
    is_package: bool = False
    line_count: int = 0
    size_bytes: int = 0
    sha256: str = ""
    parse_status: Literal["ok", "error"] = "ok"
    functions: list[str] = Field(default_factory=list)
    """Qualified names of functions and methods defined in the file."""
    classes: list[str] = Field(default_factory=list)
    import_count: int = 0


class Passage(_Model):
    passage_id: str
    file_path: str
    start_line: int
    end_line: int
    passage_type: Literal["function", "method", "class", "module"]
    symbol: str | None = None
    """Qualified name of the symbol the passage belongs to (``None`` for module passages)."""
    symbol_id: str | None = None
    part: int = 1
    total_parts: int = 1
    header: str = ""
    """One-line context (path, symbol, signature) prepended for embedding."""
    content: str
    content_sha256: str = ""
    """sha256 of ``content`` (UTF-8); lets evidence be checked against the passage it came from."""

    def embedding_text(self) -> str:
        return f"{self.header}\n{self.content}" if self.header else self.content


class Evidence(_Model):
    """One retrieved passage with full provenance (Phase 2 evidence contract)."""

    evidence_id: str
    """Stable id: ``ev_`` + 16 hex of sha256(index_id | passage_id | content_sha256).
    Identical for the same passage of the same index, across runs and reloads."""
    passage_id: str
    file_path: str
    start_line: int
    end_line: int
    snippet: str
    similarity_score: float = Field(ge=0.0, le=1.0)
    associated_symbol: str | None = None
    """Qualified symbol the passage belongs to (``None`` for module overviews)."""
    rank: int = 1
    passage_type: str | None = None
    part: int = 1
    total_parts: int = 1
    content_sha256: str = ""
    approx_tokens: int = 0
    """Approximate token count of ``snippet`` (characters / 4, rounded up)."""
    index_id: str = ""
    repository_id: str = ""
    commit: str | None = None
    source_url: str | None = None
    """Permalink to the exact lines at the pinned commit when the source is on GitHub."""
    rank_score: float | None = None
    """Score used for ordering: cosine plus any symbol boosts (``None`` when not ranked)."""


class SearchFilters(_Model):
    """Metadata filters applied before top-k selection. All given filters must match."""

    path_prefix: str | None = None
    """Repository-relative POSIX prefix, e.g. ``schedule/`` or ``src/requests/api.py``."""
    path_glob: str | None = None
    """fnmatch pattern on the repository-relative path, e.g. ``*/models.py``."""
    passage_types: list[Literal["function", "method", "class", "module"]] | None = None
    symbol: str | None = None
    """Short or qualified symbol name; matches the passage symbol or its qualified suffix."""
    exclude_tests: bool = False
    """Drop files under ``test``/``tests`` directories or named ``test_*.py`` / ``*_test.py``."""


class RetrievalDiagnostics(_Model):
    query_chars: int = 0
    k_requested: int = 0
    candidates: int = 0
    """Passages left after filtering (the pool top-k was taken from)."""
    returned: int = 0
    duplicates_removed: int = 0
    below_min_score: int = 0
    empty: bool = True
    top1_score: float = 0.0
    retrieved_tokens: int = 0
    latency_ms: float = 0.0
    backend: str = ""
    vector_store: str = ""


class SearchResult(_Model):
    query: str
    evidence: list[Evidence] = Field(default_factory=list)
    diagnostics: RetrievalDiagnostics = Field(default_factory=RetrievalDiagnostics)
    filters: SearchFilters | None = None


class FreshnessReport(_Model):
    """Whether an index still matches the repository checkout it was built from."""

    index_id: str
    stale: bool
    indexed_commit: str | None = None
    current_commit: str | None = None
    commit_changed: bool = False
    changed_files: list[str] = Field(default_factory=list)
    added_files: list[str] = Field(default_factory=list)
    removed_files: list[str] = Field(default_factory=list)


class FreeSignals(_Model):
    """Retrieval-derived RL state signals (owner: Member 1). See docs/state_signals.md.

    The first six fields map one-to-one onto ``StateVector``; the rest are extra,
    documented diagnostics the environment may use or log.
    """

    # --- StateVector "free" group (all in [0, 1]) ---
    symbol_found: float = 0.0
    name_similarity: float = 0.0
    retr_top1: float = 0.0
    retr_margin: float = 0.0
    passage_mentions_symbol: float = 0.0
    stack_match: float = 0.0

    # --- extended signals (all in [0, 1]) ---
    has_named_symbol: float = 0.0
    """Availability flag: 1 if the question names at least one code symbol."""
    has_named_file: float = 0.0
    file_found: float = 0.0
    """1 if every file named in the question exists in the index (0 if none named)."""
    symbol_in_named_file: float = 0.0
    """1 if a found symbol is defined in a named file (catches wrong-path traps)."""
    evidence_count: float = 0.0
    """Results at or above ``min_evidence_score``, divided by k."""
    source_diversity: float = 0.0
    """Distinct files among returned evidence / number of returned evidence."""
    coverage: float = 0.0
    """Share of found named symbols that have a passage in the top-k evidence."""
    missing_evidence: float = 1.0
    """1 if no evidence reaches ``min_evidence_score`` or a found symbol is not covered."""
    vocab_overlap: float = 0.0
    """Share of the question's content words that occur in the repository vocabulary."""
    retrieved_tokens: float = 0.0
    """Approx. tokens in returned evidence / token budget reference (clipped to 1)."""

    # --- context (not numeric features) ---
    named_symbols: list[str] = Field(default_factory=list)
    named_files: list[str] = Field(default_factory=list)
    nearest_symbol: str | None = None
    nearest_symbol_file: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)

    def state_fields(self) -> dict[str, float]:
        """The six values to copy into ``StateVector``."""
        return {
            k: getattr(self, k)
            for k in (
                "symbol_found", "name_similarity", "retr_top1",
                "retr_margin", "passage_mentions_symbol", "stack_match",
            )
        }  # fmt: skip

    def feature_vector(self) -> dict[str, float]:
        """All numeric signals (state fields + extended), in a fixed order."""
        return {k: v for k, v in self.model_dump().items() if isinstance(v, float)}


class RepositoryMetadata(_Model):
    repository_id: str
    name: str
    repo_path: str
    source_url: str | None = None
    commit: str | None = None
    licence: str | None = None
    status: Literal["pending", "indexing", "ready", "failed"] = "pending"
    total_files: int = 0
    indexed_files: int = 0
    failed_files: int = 0
    total_symbols: int = 0


class IndexArtifacts(_Model):
    """Paths of the written artefacts plus the loaded index content."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    schema_version: str = INDEX_SCHEMA_VERSION
    index_id: str = ""
    """``<repository_id>@<commit12>-<config8>``: changes when the snapshot or index config changes."""
    tool_versions: dict[str, str] = Field(default_factory=dict)
    output_dir: str
    symbols_path: str
    callgraph_path: str
    passages_path: str
    manifest_path: str
    vector_index_path: str | None = None
    vector_ids_path: str | None = None
    repository: RepositoryMetadata
    files: list[FileMetadata] = Field(default_factory=list)
    symbols: list[Symbol] = Field(default_factory=list)
    imports: list[ImportInfo] = Field(default_factory=list)
    call_edges: list[CallEdge] = Field(default_factory=list)
    passages: list[Passage] = Field(default_factory=list)
    errors: list[IndexIssue] = Field(default_factory=list)

    # ---- convenience lookups (read-only helpers for the verifier / agent) ----

    def file_paths(self) -> set[str]:
        return {f.path for f in self.files}

    def find_symbols(
        self, name: str, file: str | None = None, type: str | None = None
    ) -> list[FunctionMetadata | ClassMetadata]:
        """Match by short name or qualified name, optionally filtered by file/type."""
        out = []
        for s in self.symbols:
            if name not in (s.name, s.qualified_name):
                continue
            if file is not None and s.file != file:
                continue
            if type is not None and s.type != type:
                continue
            out.append(s)
        return out

    def callers_of(self, callee: str) -> list[CallEdge]:
        """Edges whose callee short name or resolved qualified name equals ``callee``."""
        return [e for e in self.call_edges if callee in (e.callee, e.callee_qualified)]

    def callees_of(self, caller: str) -> list[CallEdge]:
        """Edges whose caller short name or qualified name equals ``caller``."""
        return [e for e in self.call_edges if caller in (e.caller_name, e.caller)]


# =============================================================================
# 3. LLM, Baselines & Benchmark Datasets (owner: Member 3)
# =============================================================================

class GenerationResult(_Model):
    """Result of running inference with the frozen code LLM."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    peak_vram_mb: float = 0.0
    entropy: float = 0.0
    min_token_prob: float = 1.0
    finish_reason: str = "stop"
    is_mock: bool = False
    model_name: str = ""


class RLAction(str, Enum):
    """Canonical 6-action space for the RepoGuard RL controller."""

    SEARCH = "search"
    INSPECT = "inspect"
    VERIFY = "verify"
    ANSWER = "answer"
    ANSWER_WITH_EVIDENCE = "answer_with_evidence"
    ABSTAIN = "abstain"


class StateVector(_Model):
    """Standard 18-dimensional normalized state vector observation for RepoGuard policy."""

    # Free retrieval & repository signals (10)
    symbol_found: float = 0.0
    name_similarity: float = 0.0
    retr_top1: float = 0.0
    retr_margin: float = 0.0
    passage_mentions_symbol: float = 0.0
    stack_match: float = 1.0
    file_found: float = 0.0
    symbol_in_named_file: float = 0.0
    evidence_count: float = 0.0
    missing_evidence: float = 0.0

    # Generation uncertainty & verification support (3)
    entropy: float = 0.0
    min_token_prob: float = 0.0
    verify_support: float = 0.0

    # Progress flags (3)
    did_search: float = 0.0
    did_inspect: float = 0.0
    did_verify: float = 0.0

    # Resource budget & Risk slider (2)
    tokens_spent: float = 0.0
    risk_lambda: float = 1.0

    @classmethod
    def from_free_signals(cls, sig: FreeSignals, risk_lambda: float = 1.0) -> "StateVector":
        """Construct an initial 18-dim StateVector from step-0 retrieval FreeSignals."""
        return cls(
            **sig.state_fields(),
            file_found=sig.file_found,
            symbol_in_named_file=sig.symbol_in_named_file,
            evidence_count=sig.evidence_count,
            missing_evidence=sig.missing_evidence,
            risk_lambda=float(risk_lambda),
        )

    def to_tensor(self) -> list[float]:
        """Return 18-dim feature vector normalized strictly into [0.0, 1.0]."""
        raw = [
            self.symbol_found,
            self.name_similarity,
            self.retr_top1,
            self.retr_margin,
            self.passage_mentions_symbol,
            self.stack_match,
            self.file_found,
            self.symbol_in_named_file,
            self.evidence_count,
            self.missing_evidence,
            self.entropy,
            self.min_token_prob,
            self.verify_support,
            self.did_search,
            self.did_inspect,
            self.did_verify,
            self.tokens_spent,
            float(self.risk_lambda) / 5.0,
        ]
        return [float(min(1.0, max(0.0, v))) for v in raw]


class BaselineType(str, Enum):
    ALWAYS_ANSWER = "always_answer"
    ALWAYS_EVIDENCE = "always_evidence"
    THRESHOLD_GATE = "threshold_gate"


class BenchmarkQuestion(_Model):
    """A repository-grounded evaluation question with ground truth annotations."""

    question_id: str
    repository: str
    commit: str
    question_type: str
    question: str
    expected_action: Literal["answer", "answer_with_evidence", "abstain"]
    is_trap: bool
    ground_truth_answer: str
    target_symbol: str | None = None
    target_file: str | None = None
    relevant_lines: list[int] = Field(default_factory=list)


class BaselineRunOutput(_Model):
    """Recorded trace of executing a baseline against a single question."""

    question_id: str
    baseline: BaselineType
    model_name: str
    question: str
    answer: str
    abstained: bool
    evidence_ids: list[str] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    is_mock: bool = False

