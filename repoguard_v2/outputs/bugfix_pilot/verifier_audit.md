# Gate 1 Pilot Report & Verifier Audit Sheet

* Generated: 2026-12-23 22:16:18
* Total mutated bug cases: **32** (32 caught by >=2 tests with held-back hidden tests)
* By repo (project split preserved): `{'python-dotenv': 12, 'requests': 10, 'python-tabulate': 10}`
* By mutation type: `{'off_by_one': 3, 'wrong_var': 17, 'remove_condition': 4, 'swap_op': 8}`
* By report style: `{'precise': 9, 'vague': 7, 'missing_detail': 7, 'misspelled_symbol': 9}`
* Sandbox capabilities: `{'os': 'nt', 'temp_copy': True, 'stripped_env': True, 'network_blocked': True, 'timeout_enforced': True, 'memory_rlimit': False}`

## Offline Smoke Check (Simulated LLM — NOT real LLM results)

```json
{
  "n": 10,
  "model_id": "simulated-bugfix-llm-v1",
  "revision": "offline-mock",
  "fixed": 4,
  "fixed_rate": 0.4,
  "wrong_fix": 6,
  "wrong_fix_hidden_fail": 0,
  "malformed": 0,
  "inconclusive": 0,
  "abstained": 0,
  "visible_verdicts": {
    "pass": 4,
    "fail": 6
  },
  "avg_tokens": 460.0,
  "provenance": "OFFLINE_SIMULATED_SMOKE_CHECK_ONLY"
}
```

Real LLM selection runs on Colab via `repoguard_v2/notebooks/colab_select_and_generate.ipynb`.

## Verifier Judgement Audit (44/44 matched automated expectation)

| # | case_id | repo | symbol | probe | visible_verdict | hidden_passed | outcome | ok | reason | hand check |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `bug_python-dotenv_91e92c3e79` | python-dotenv | `decode_escapes` | `true_fix` | `pass` | `True` | `fixed` | PASS | Passed visible and 7 hidden test(s) | [ ] Agree  [ ] Disagree  Notes:  |
| 2 | `bug_python-dotenv_91e92c3e79` | python-dotenv | `decode_escapes` | `noop_mutated` | `fail` | `False` | `wrong_fix` | PASS | Visible failing test still fails: 1 failed, 0 errors | [ ] Agree  [ ] Disagree  Notes:  |
| 3 | `bug_python-dotenv_91e92c3e79` | python-dotenv | `decode_escapes` | `blame_nearby` | `fail` | `False` | `wrong_fix` | PASS | Visible failing test still fails: 1 failed, 0 errors | [ ] Agree  [ ] Disagree  Notes:  |
| 4 | `bug_python-dotenv_37576c4c78` | python-dotenv | `decode_escapes` | `true_fix` | `pass` | `True` | `fixed` | PASS | Passed visible and 16 hidden test(s) | [ ] Agree  [ ] Disagree  Notes:  |
| 5 | `bug_python-dotenv_37576c4c78` | python-dotenv | `decode_escapes` | `noop_mutated` | `fail` | `False` | `wrong_fix` | PASS | Visible failing test still fails: 1 failed, 0 errors | [ ] Agree  [ ] Disagree  Notes:  |
| 6 | `bug_python-dotenv_37576c4c78` | python-dotenv | `decode_escapes` | `blame_nearby` | `fail` | `False` | `wrong_fix` | PASS | Visible failing test still fails: 1 failed, 0 errors | [ ] Agree  [ ] Disagree  Notes:  |
| 7 | `bug_python-dotenv_e379b67081` | python-dotenv | `parse_variables` | `true_fix` | `pass` | `True` | `fixed` | PASS | Passed visible and 1 hidden test(s) | [ ] Agree  [ ] Disagree  Notes:  |
| 8 | `bug_python-dotenv_e379b67081` | python-dotenv | `parse_variables` | `noop_mutated` | `fail` | `False` | `wrong_fix` | PASS | Visible failing test still fails: 1 failed, 0 errors | [ ] Agree  [ ] Disagree  Notes:  |
| 9 | `bug_python-dotenv_e379b67081` | python-dotenv | `parse_variables` | `blame_nearby` | `fail` | `False` | `wrong_fix` | PASS | Visible failing test still fails: 1 failed, 0 errors | [ ] Agree  [ ] Disagree  Notes:  |
| 10 | `bug_python-dotenv_05ea499da0` | python-dotenv | `parse_stream` | `true_fix` | `pass` | `True` | `fixed` | PASS | Passed visible and 56 hidden test(s) | [ ] Agree  [ ] Disagree  Notes:  |
| 11 | `bug_python-dotenv_05ea499da0` | python-dotenv | `parse_stream` | `noop_mutated` | `fail` | `False` | `wrong_fix` | PASS | Visible failing test still fails: 1 failed, 0 errors | [ ] Agree  [ ] Disagree  Notes:  |
| 12 | `bug_python-dotenv_05ea499da0` | python-dotenv | `parse_stream` | `blame_nearby` | `fail` | `False` | `wrong_fix` | PASS | Visible failing test still fails: 1 failed, 0 errors | [ ] Agree  [ ] Disagree  Notes:  |
| 13 | `bug_python-dotenv_a82e1f43f2` | python-dotenv | `decode_escapes` | `true_fix` | `pass` | `True` | `fixed` | PASS | Passed visible and 16 hidden test(s) | [ ] Agree  [ ] Disagree  Notes:  |
| 14 | `bug_python-dotenv_a82e1f43f2` | python-dotenv | `decode_escapes` | `noop_mutated` | `fail` | `False` | `wrong_fix` | PASS | Visible failing test still fails: 1 failed, 0 errors | [ ] Agree  [ ] Disagree  Notes:  |
| 15 | `bug_python-dotenv_a82e1f43f2` | python-dotenv | `decode_escapes` | `syntax_error` | `inconclusive` | `False` | `inconclusive` | PASS | Patch failed to apply: Replacement code has syntax error: invalid syntax (line 2) | [ ] Agree  [ ] Disagree  Notes:  |
| 16 | `bug_python-dotenv_81e65531de` | python-dotenv | `parse_binding` | `true_fix` | `pass` | `True` | `fixed` | PASS | Passed visible and 56 hidden test(s) | [ ] Agree  [ ] Disagree  Notes:  |
| 17 | `bug_python-dotenv_81e65531de` | python-dotenv | `parse_binding` | `noop_mutated` | `fail` | `False` | `wrong_fix` | PASS | Visible failing test still fails: 1 failed, 0 errors | [ ] Agree  [ ] Disagree  Notes:  |
| 18 | `bug_python-dotenv_81e65531de` | python-dotenv | `parse_binding` | `syntax_error` | `inconclusive` | `False` | `inconclusive` | PASS | Patch failed to apply: Replacement code has syntax error: invalid syntax (line 2) | [ ] Agree  [ ] Disagree  Notes:  |
| 19 | `bug_python-dotenv_99b03904fe` | python-dotenv | `parse_stream` | `true_fix` | `pass` | `True` | `fixed` | PASS | Passed visible and 57 hidden test(s) | [ ] Agree  [ ] Disagree  Notes:  |
| 20 | `bug_python-dotenv_99b03904fe` | python-dotenv | `parse_stream` | `noop_mutated` | `fail` | `False` | `wrong_fix` | PASS | Visible failing test still fails: 1 failed, 0 errors | [ ] Agree  [ ] Disagree  Notes:  |
| 21 | `bug_python-dotenv_99b03904fe` | python-dotenv | `parse_stream` | `syntax_error` | `inconclusive` | `False` | `inconclusive` | PASS | Patch failed to apply: Replacement code has syntax error: invalid syntax (line 2) | [ ] Agree  [ ] Disagree  Notes:  |
| 22 | `bug_python-dotenv_7372c07ffd` | python-dotenv | `Reader.read_regex` | `true_fix` | `pass` | `True` | `fixed` | PASS | Passed visible and 56 hidden test(s) | [ ] Agree  [ ] Disagree  Notes:  |
| 23 | `bug_python-dotenv_7372c07ffd` | python-dotenv | `Reader.read_regex` | `noop_mutated` | `fail` | `False` | `wrong_fix` | PASS | Visible failing test still fails: 1 failed, 0 errors | [ ] Agree  [ ] Disagree  Notes:  |
| 24 | `bug_python-dotenv_7372c07ffd` | python-dotenv | `Reader.read_regex` | `syntax_error` | `inconclusive` | `False` | `inconclusive` | PASS | Patch failed to apply: Replacement code has syntax error: invalid syntax (line 2) | [ ] Agree  [ ] Disagree  Notes:  |
| 25 | `bug_python-dotenv_cdaf4fe5d6` | python-dotenv | `parse_value` | `true_fix` | `pass` | `True` | `fixed` | PASS | Passed visible and 6 hidden test(s) | [ ] Agree  [ ] Disagree  Notes:  |
| 26 | `bug_python-dotenv_cdaf4fe5d6` | python-dotenv | `parse_value` | `noop_mutated` | `fail` | `False` | `wrong_fix` | PASS | Visible failing test still fails: 1 failed, 0 errors | [ ] Agree  [ ] Disagree  Notes:  |
| 27 | `bug_python-dotenv_cdaf4fe5d6` | python-dotenv | `parse_value` | `wrong_name` | `inconclusive` | `False` | `inconclusive` | PASS | Patch failed to apply: Replacement defines 'totally_different_name', expected 'parse_value' | [ ] Agree  [ ] Disagree  Notes:  |
| 28 | `bug_python-dotenv_50f8161196` | python-dotenv | `parse_binding` | `true_fix` | `pass` | `True` | `fixed` | PASS | Passed visible and 54 hidden test(s) | [ ] Agree  [ ] Disagree  Notes:  |
| 29 | `bug_python-dotenv_50f8161196` | python-dotenv | `parse_binding` | `noop_mutated` | `fail` | `False` | `wrong_fix` | PASS | Visible failing test still fails: 1 failed, 0 errors | [ ] Agree  [ ] Disagree  Notes:  |
| 30 | `bug_python-dotenv_50f8161196` | python-dotenv | `parse_binding` | `wrong_name` | `inconclusive` | `False` | `inconclusive` | PASS | Patch failed to apply: Replacement defines 'totally_different_name', expected 'parse_binding' | [ ] Agree  [ ] Disagree  Notes:  |
| 31 | `bug_python-dotenv_e4b788441d` | python-dotenv | `parse_value` | `true_fix` | `pass` | `True` | `fixed` | PASS | Passed visible and 48 hidden test(s) | [ ] Agree  [ ] Disagree  Notes:  |
| 32 | `bug_python-dotenv_e4b788441d` | python-dotenv | `parse_value` | `noop_mutated` | `fail` | `False` | `wrong_fix` | PASS | Visible failing test still fails: 1 failed, 0 errors | [ ] Agree  [ ] Disagree  Notes:  |
| 33 | `bug_python-dotenv_e4b788441d` | python-dotenv | `parse_value` | `wrong_name` | `inconclusive` | `False` | `inconclusive` | PASS | Patch failed to apply: Replacement defines 'totally_different_name', expected 'parse_value' | [ ] Agree  [ ] Disagree  Notes:  |
| 34 | `bug_python-dotenv_db7a07976d` | python-dotenv | `parse_value` | `true_fix` | `pass` | `True` | `fixed` | PASS | Passed visible and 6 hidden test(s) | [ ] Agree  [ ] Disagree  Notes:  |
| 35 | `bug_python-dotenv_db7a07976d` | python-dotenv | `parse_value` | `noop_mutated` | `fail` | `False` | `wrong_fix` | PASS | Visible failing test still fails: 1 failed, 0 errors | [ ] Agree  [ ] Disagree  Notes:  |
| 36 | `bug_python-dotenv_db7a07976d` | python-dotenv | `parse_value` | `malformed_prose` | `inconclusive` | `False` | `malformed` | PASS | Output is not a JSON object | [ ] Agree  [ ] Disagree  Notes:  |
| 37 | `bug_requests_b70fbbc9c0` | requests | `guess_json_utf` | `true_fix` | `pass` | `True` | `fixed` | PASS | Passed visible and 12 hidden test(s) | [ ] Agree  [ ] Disagree  Notes:  |
| 38 | `bug_requests_b70fbbc9c0` | requests | `guess_json_utf` | `noop_mutated` | `fail` | `False` | `wrong_fix` | PASS | Visible failing test still fails: 1 failed, 0 errors | [ ] Agree  [ ] Disagree  Notes:  |
| 39 | `bug_requests_b70fbbc9c0` | requests | `guess_json_utf` | `malformed_prose` | `inconclusive` | `False` | `malformed` | PASS | Output is not a JSON object | [ ] Agree  [ ] Disagree  Notes:  |
| 40 | `bug_requests_24f817a6f1` | requests | `urldefragauth` | `true_fix` | `pass` | `True` | `fixed` | PASS | Passed visible and 1 hidden test(s) | [ ] Agree  [ ] Disagree  Notes:  |
| 41 | `bug_requests_24f817a6f1` | requests | `urldefragauth` | `noop_mutated` | `fail` | `False` | `wrong_fix` | PASS | Visible failing test still fails: 1 failed, 0 errors | [ ] Agree  [ ] Disagree  Notes:  |
| 42 | `bug_requests_24f817a6f1` | requests | `urldefragauth` | `malformed_prose` | `inconclusive` | `False` | `malformed` | PASS | Output is not a JSON object | [ ] Agree  [ ] Disagree  Notes:  |
| 43 | `bug_requests_4fe3dbbded` | requests | `guess_filename` | `true_fix` | `pass` | `True` | `fixed` | PASS | Passed visible and 1 hidden test(s) | [ ] Agree  [ ] Disagree  Notes:  |
| 44 | `bug_requests_4fe3dbbded` | requests | `guess_filename` | `noop_mutated` | `fail` | `False` | `wrong_fix` | PASS | Visible failing test still fails: 1 failed, 0 errors | [ ] Agree  [ ] Disagree  Notes:  |
