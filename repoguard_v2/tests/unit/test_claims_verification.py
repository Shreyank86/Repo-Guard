import pytest

from repoguard_v2.claims.extract import extract_from_prose, parse_generation
from repoguard_v2.types import Claim, ClaimType as T, VerdictStatus as S
from repoguard_v2.verification.verifier import matches_gold, verify, verify_claim

PHRASINGS = [
    ("The class `Job` is defined in `src/minipkg/core.py`.", T.DEFINED_IN),
    ("`minipkg.core.Job` is defined in `src/minipkg/core.py`.", T.DEFINED_IN),
    ("The `Job` class can be found in `src/minipkg/core.py`.", T.DEFINED_IN),
    ("`src/minipkg/core.py` defines the class `Job`.", T.DEFINED_IN),
    ("The relative path is `src/minipkg/core.py`.", T.FILE_EXISTS),
    ("`src/minipkg/core.py` imports `Hashable` from `collections.abc`.", T.IMPORTS),
    ("`Job.at` accepts a `tz` parameter.", T.HAS_PARAMETER),
    ("The timezone argument declared by `Job.at` is `tz`.", T.HAS_PARAMETER),
    ("`every` calls `default_scheduler.every`.", T.CALLS),
]


@pytest.mark.parametrize("text,kind", PHRASINGS)
def test_prose_phrasings_extract_and_verify(text, kind, mini_index):
    claims = extract_from_prose(text)
    assert claims and claims[0].type == kind
    assert verify(claims, mini_index).overall == "VERIFIED", verify(claims, mini_index).verdicts


def test_structured_output_and_textual_abstain():
    status, _, claims, ok, stats = parse_generation(
        '{"status": "answer", "answer": "Job is in core.", '
        '"claims": [{"type": "defined_in", "symbol": "Job", "file": "src/minipkg/core.py", "evidence_id": "E1"}]}')
    assert status == "answer" and ok and claims[0].evidence_id == "E1" and stats.path == "structured"
    status, _, claims, ok, _ = parse_generation("ABSTAIN\nThe class `Job` is defined in `x.py`.")
    assert status == "insufficient_evidence" and claims == [] and not ok


def test_zero_claims_is_not_verified(mini_index):
    status, _, claims, _, stats = parse_generation("It formats things nicely.")
    assert status == "answer" and claims == [] and stats.path == "none"
    assert verify(claims, mini_index).overall == "NO_CLAIMS"


@pytest.mark.parametrize("claim,expected", [
    (Claim(T.DEFINED_IN, symbol="Job", file="src/minipkg/util.py"), S.REFUTED),       # wrong file
    (Claim(T.DEFINED_IN, symbol="Jobb", file="src/minipkg/core.py"), S.REFUTED),      # near-miss name
    (Claim(T.DEFINED_IN, symbol="slugify", file="minipkg/util.py"), S.VERIFIED),      # unique suffix path
    (Claim(T.EXISTS, symbol="minipkg.slugify"), S.VERIFIED),                          # re-export alias
    (Claim(T.FILE_EXISTS, file="src/minipkg/nope.py"), S.REFUTED),
    (Claim(T.IMPORTS, file="src/minipkg/core.py", name="Hashable", module="typing"), S.REFUTED),
    (Claim(T.IMPORTS, file="src/minipkg/core.py", name="datetime"), S.VERIFIED),
    (Claim(T.HAS_PARAMETER, symbol="Job.at", parameter="timeout"), S.REFUTED),
    (Claim(T.HAS_PARAMETER, symbol="Job", parameter="interval"), S.VERIFIED),         # class -> __init__
    (Claim(T.CALLS, symbol="Scheduler.run_pending", callee="Scheduler._run_job"), S.VERIFIED),
    (Claim(T.CALLS, symbol="Scheduler._run_job", callee="run"), S.PARTIALLY_VERIFIED),  # job.run(): unresolved target
    (Claim(T.CALLS, symbol="parse_duration", callee="slugify"), S.REFUTED),
    (Claim(T.HAS_PARAMETER, symbol="Job.at"), S.UNSUPPORTED),                          # malformed
])
def test_verdicts(claim, expected, mini_index):
    v = verify_claim(claim, mini_index)
    assert v.status == expected, v.reason
    assert v.reason


def test_gold_matching(mini_index):
    gold = Claim(T.DEFINED_IN, symbol="minipkg.core.Job", file="src/minipkg/core.py")
    good = verify_claim(Claim(T.DEFINED_IN, symbol="Job", file="src/minipkg/core.py"), mini_index)
    other = verify_claim(Claim(T.DEFINED_IN, symbol="Scheduler", file="src/minipkg/core.py"), mini_index)
    assert matches_gold(gold, good, mini_index) and not matches_gold(gold, other, mini_index)
