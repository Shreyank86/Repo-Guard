# RepoGuard — Claim Extractor Remediation Report (Phase 1)

**Date:** December 2, 2026  
**Scope:** `src/repoguard/verification/claim_extractor.py` and `tests/unit/test_claim_extractor.py` ONLY (zero changes to `environment.py`, rewards, DQN, prompts, datasets, or evaluation).

---

## 1. Files Changed

- `src/repoguard/verification/claim_extractor.py`
- `tests/unit/test_claim_extractor.py`

---

## 2. Behaviour Before vs After

- **Before:**
  - `extract_claims()` matched positive structural regexes without checking for negation cues earlier in the same sentence/clause (allowing `"ABSTAIN ... does not contain any information about the DotEnv class is defined in ..."` to emit a positive `Claim`).
  - Semicolon-separated clauses (`;`) were not split as claim boundaries.
  - Non-string/empty inputs were passed directly to `_answer_prose()`.
- **After:**
  - Added `_is_negated_context(prose, match)` checking the enclosing sentence/clause for negation cues (`not`, `no`, `never`, `neither`, `nor`, `cannot`, `can't`, `won't`, `wouldn't`, `shouldn't`, `couldn't`, `doesn't`, `don't`, `didn't`, `isn't`, `aren't`, `wasn't`, `weren't`, `without`, `lack/lacks/lacking`, `absent`, `missing`), preventing negated statements from becoming positive claims.
  - Added `;` as a clause boundary in `_START` and `_END` to support multiple claims in one sentence.
  - Guarded `extract_claims()` against `None`, non-string, and whitespace-only inputs.

---

## 3. Compatibility & Known Limitations

- **Public API & Schema Preserved:** `Claim` (`src/repoguard/verification/models.py`) and `extract_claims(text: str) -> list[Claim]` are 100% unchanged; all existing callers and verifier contracts remain intact.
- **Known Limitation:** `Claim` represents positive structural assertions only (no `polarity` field); negated claims are safely suppressed (`[]`) rather than emitted as negative `Claim` objects.

---

## 4. Tests Added & Results

- Added `test_negated_sentences_and_abstain_never_produce_positive_claims` and `test_semicolon_multiple_claims_dotted_identifiers_and_empty_malformed` in `tests/unit/test_claim_extractor.py`.
- **Claim Extractor + Verifier Unit Tests:** `HF_HUB_OFFLINE=1 .\.venv\Scripts\python.exe -m pytest tests/unit/test_claim_extractor.py tests/unit/test_verifier.py -v` → **44 passed, exit code 0** (`0.17s`).
- **Ruff:** `.\.venv\Scripts\python.exe -m ruff check src/repoguard/verification/claim_extractor.py tests/unit/test_claim_extractor.py` → **All checks passed**.
- **Full Offline CI Suite:** `HF_HUB_OFFLINE=1 .\.venv\Scripts\python.exe -m pytest -m "not dvc_data" -q` (executed).
