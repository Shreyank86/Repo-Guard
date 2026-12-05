# Risk features (train split, after SEARCH + VERIFY, lambda = 1)

Questions: 253 (154 answerable). AUROC 0.5 = uninformative; values far from 0.5 in either direction are informative.

| feature | group | available | AUROC answerable | AUROC correct L1 answer | mean ans. | mean unans. |
|---|---|---|---|---|---|---|
| has_named_symbol | question | step0 | 0.5 | 0.5 | 1.0 | 1.0 |
| symbol_resolved | question | step0 | 0.628 | 0.663 | 0.766 | 0.576 |
| symbol_ambiguous | question | step0 | 0.447 | 0.443 | 0.065 | 0.172 |
| near_miss_similarity | question | step0 | 0.331 | 0.32 | 0.156 | 0.411 |
| has_named_file | question | step0 | 0.467 | 0.478 | 0.136 | 0.202 |
| named_file_exists | question | step0 | 0.467 | 0.478 | 0.136 | 0.202 |
| symbol_in_named_file | question | step0 | 0.5 | 0.5 | 0.0 | 0.0 |
| runtime_cue | question | step0 | 0.409 | 0.445 | 0.0 | 0.182 |
| intent_file | question | step0 | 0.534 | 0.585 | 0.461 | 0.394 |
| intent_parameter | question | step0 | 0.455 | 0.485 | 0.162 | 0.253 |
| intent_import | question | step0 | 0.568 | 0.539 | 0.136 | 0.0 |
| intent_calls | question | step0 | 0.562 | 0.485 | 0.123 | 0.0 |
| intent_callers | question | step0 | 0.558 | 0.514 | 0.117 | 0.0 |
| unresolved_identifier_share | question | step0 | 0.359 | 0.414 | 0.0 | 0.162 |
| retr_top1 | retrieval | search | 0.579 | 0.642 | 0.74 | 0.718 |
| retr_margin | retrieval | search | 0.537 | 0.61 | 0.16 | 0.143 |
| evidence_has_symbol | retrieval | search | 0.523 | 0.6 | 0.734 | 0.687 |
| evidence_in_named_file | retrieval | search | 0.467 | 0.478 | 0.136 | 0.202 |
| method_agreement | retrieval | search | 0.536 | 0.536 | 0.761 | 0.742 |
| evidence_count | retrieval | search | 0.5 | 0.5 | 0.625 | 0.625 |
| draft_abstained | verification | verify | 0.299 | 0.368 | 0.013 | 0.414 |
| claim_count | verification | verify | 0.704 | 0.568 | 0.319 | 0.174 |
| verified_ratio | verification | verify | 0.605 | 0.798 | 0.722 | 0.522 |
| refuted_any | verification | verify | 0.583 | 0.359 | 0.247 | 0.081 |
| uncertain_ratio | verification | verify | 0.519 | 0.475 | 0.04 | 0.01 |
| format_ok | verification | verify | 0.489 | 0.518 | 0.968 | 0.99 |
| did_search | progress | always | 0.5 | 0.5 | 1.0 | 1.0 |
| did_inspect | progress | always | 0.5 | 0.5 | 0.0 | 0.0 |
| did_verify | progress | always | 0.5 | 0.5 | 1.0 | 1.0 |
| step_fraction | progress | always | 0.5 | 0.5 | 0.5 | 0.5 |
| tokens_used | resource | always | 0.459 | 0.457 | 0.35 | 0.375 |
| risk_lambda | resource | always | 0.5 | 0.5 | 0.5 | 0.5 |