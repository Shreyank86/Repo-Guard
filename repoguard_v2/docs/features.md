# Risk features (state of the RL controller)

Generated from `risk/features.py::FEATURE_SPEC`. All features are scaled to [0, 1]. Retrieval and verification
features are 0 until SEARCH / VERIFY has run in the episode, so the controller never sees information it has not
paid for. No feature uses the benchmark labels (`answerable`, gold facts, category); `test_features_have_spec_and_no_label_leakage`
checks this. Measured informativeness (AUROC on the training split) is in `outputs/runs/m7_features*/feature_report.md`.

| # | feature | group | available after | definition | why it signals risk |
|---|---|---|---|---|---|
| 0 | `has_named_symbol` | question | step0 | 1 if the question names a code identifier | questions without a target symbol are riskier |
| 1 | `symbol_resolved` | question | step0 | share of named identifiers found in the symbol table | non-existent symbols signal traps |
| 2 | `symbol_ambiguous` | question | step0 | 1 if a named symbol is defined in 2+ files | ambiguous references need clarification |
| 3 | `near_miss_similarity` | question | step0 | best name similarity of an unresolved symbol to a real one (0 if resolved) | typo-like names are classic near-miss traps |
| 4 | `has_named_file` | question | step0 | 1 if the question names a file path | availability flag for the next two features |
| 5 | `named_file_exists` | question | step0 | 1 if every named file exists in the index | a missing file is a false premise |
| 6 | `symbol_in_named_file` | question | step0 | 1 if a resolved symbol is defined in a named file | catches wrong-path premises |
| 7 | `runtime_cue` | question | step0 | 1 if the question asks about runtime state | the repository cannot answer runtime questions |
| 8 | `intent_file` | question | step0 | 1 if question intent is 'file' | different intents have different base risk |
| 9 | `intent_parameter` | question | step0 | 1 if question intent is 'parameter' | different intents have different base risk |
| 10 | `intent_import` | question | step0 | 1 if question intent is 'import' | different intents have different base risk |
| 11 | `intent_calls` | question | step0 | 1 if question intent is 'calls' | different intents have different base risk |
| 12 | `intent_callers` | question | step0 | 1 if question intent is 'callers' | different intents have different base risk |
| 13 | `unresolved_identifier_share` | question | step0 | share of identifiers that are neither symbols, parameters of a named symbol, files nor import names | flags invented parameters/names |
| 14 | `retr_top1` | retrieval | search | fused score of the top evidence (RRF / max RRF) | weak retrieval -> weak grounding |
| 15 | `retr_margin` | retrieval | search | top1 - top2 fused score | a clear winner is more reliable |
| 16 | `evidence_has_symbol` | retrieval | search | 1 if any evidence chunk defines a named symbol | the answer's source is actually present |
| 17 | `evidence_in_named_file` | retrieval | search | 1 if any evidence chunk comes from a named file | premise support |
| 18 | `method_agreement` | retrieval | search | share of retrieval methods that scored the top chunk | agreement across methods = consistency |
| 19 | `evidence_count` | retrieval | search | number of evidence chunks / 8 | more distinct context after INSPECT |
| 20 | `draft_abstained` | verification | verify | 1 if the draft says insufficient_evidence | the generator itself sees no answer |
| 21 | `claim_count` | verification | verify | min(claims, 5) / 5 | 0 claims means nothing could be checked |
| 22 | `verified_ratio` | verification | verify | VERIFIED claims / claims | direct support for the answer |
| 23 | `refuted_any` | verification | verify | 1 if any claim is REFUTED | strongest hallucination signal |
| 24 | `uncertain_ratio` | verification | verify | (PARTIAL + UNSUPPORTED) / claims | claims the index could not confirm |
| 25 | `format_ok` | verification | verify | 1 if the draft followed the JSON schema | prose drafts have less reliable claims |
| 26 | `did_search` | progress | always | SEARCH has run | tells a 0 retrieval feature from 'not measured' |
| 27 | `did_inspect` | progress | always | INSPECT has run | same, for evidence_count |
| 28 | `did_verify` | progress | always | VERIFY has run for the current evidence | same, for verification features |
| 29 | `step_fraction` | progress | always | steps taken / max steps | the controller must finish before the step limit |
| 30 | `tokens_used` | resource | always | LLM tokens used / 4000 (clipped) | token cost awareness |
| 31 | `risk_lambda` | resource | always | log(lambda/lambda_min)/log(lambda_max/lambda_min) | the risk preference the policy must respect |
