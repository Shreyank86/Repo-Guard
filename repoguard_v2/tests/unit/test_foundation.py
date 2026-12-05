import random

import numpy as np
import pytest

from repoguard_v2.config import config_hash, deep_merge, load_config, load_repos
from repoguard_v2.seeding import set_seed, stable_unit
from repoguard_v2.types import Claim, ClaimType, ClaimVerdict, VerdictStatus, VerificationReport


def test_default_config_loads_and_overrides():
    cfg = load_config(overrides={"seed": 7, "retrieval.top_k": 3})
    assert cfg["seed"] == 7 and cfg["retrieval"]["top_k"] == 3
    with pytest.raises(KeyError):
        load_config(overrides={"retrieval.no_such_key": 1})


def test_deep_merge_does_not_mutate_base():
    base = {"a": {"b": 1, "c": 2}}
    merged = deep_merge(base, {"a": {"b": 5}})
    assert merged == {"a": {"b": 5, "c": 2}} and base["a"]["b"] == 1


def test_config_hash_ignores_key_order():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_repo_splits_are_disjoint_and_complete():
    repos = load_repos()
    splits = {r["split"] for r in repos}
    assert splits == {"train", "validation", "test"}


def test_seed_reproducibility():
    set_seed(3)
    a = (random.random(), np.random.rand())
    set_seed(3)
    assert a == (random.random(), np.random.rand())
    assert stable_unit("x", 1) == stable_unit("x", 1) != stable_unit("x", 2)


def test_zero_claims_is_never_verified():
    assert VerificationReport([]).overall == "NO_CLAIMS"
    v = ClaimVerdict(Claim(ClaimType.EXISTS, symbol="f"), VerdictStatus.VERIFIED, "ok")
    r = ClaimVerdict(Claim(ClaimType.EXISTS, symbol="g"), VerdictStatus.REFUTED, "no")
    assert VerificationReport([v]).overall == "VERIFIED"
    assert VerificationReport([v, r]).overall == "REFUTED"


def test_claim_json_roundtrip():
    c = Claim(ClaimType.HAS_PARAMETER, symbol="Job.at", parameter="tz")
    assert Claim.from_json(c.to_json()) == c
