# Reward simulation on the training split (exact replay, before any training)

Gate rule: max abstain_optimal_share < 0.9, ABSTAIN never oracle-optimal when a correct answer is reachable, and ABSTAIN not the best fixed strategy for lambda <= 1 -> **PASSED**

Strict proxy rule (first version): max_lambda abstain_optimal_share < 0.9 and at lambda=1 abstain_optimal_share <= unanswerable_share + 0.15 -> **FAILED** (see docs/reward.md for why it was replaced)

| lambda | correct reachable | ABSTAIN optimal although correct reachable |
|---|---|---|
| 0.25 | 102 | 0 |
| 0.5 | 102 | 0 |
| 1.0 | 102 | 0 |
| 2.0 | 102 | 0 |
| 4.0 | 102 | 0 |

| lambda | ABSTAIN-optimal share | answerable share | oracle mean return | always-ABSTAIN return | best fixed strategy |
|---|---|---|---|---|---|
| 0.25 | 0.3913 | 0.6087 | 0.5265 | -0.1087 | SEARCH > INSPECT > ANSWER_WITH_EVIDENCE (0.245) |
| 0.5 | 0.5138 | 0.6087 | 0.4887 | -0.1087 | SEARCH > INSPECT > ANSWER_WITH_EVIDENCE (0.1447) |
| 1.0 | 0.585 | 0.6087 | 0.4764 | -0.1087 | SEARCH > INSPECT > ANSWER_WITH_EVIDENCE (-0.0559) |
| 2.0 | 0.585 | 0.6087 | 0.4764 | -0.1087 | ABSTAIN (-0.1087) |
| 4.0 | 0.585 | 0.6087 | 0.4764 | -0.1087 | ABSTAIN (-0.1087) |

## Mean return of competing strategies per scenario group

### lambda = 0.25

| scenario | n | ANSWER | ABSTAIN | SEARCH>AWE | SEARCH>VERIFY>AWE | SEARCH>INSPECT>AWE |
|---|---|---|---|---|---|---|
| clearly_answerable | 73 | 0.1886 | -0.5 | 0.5325 | 0.5025 | 0.5645 |
| contradictory_premise | 44 | -0.2667 | 0.5 | -0.0212 | -0.0512 | -0.0189 |
| difficult_answerable | 57 | -0.2209 | -0.5 | 0.227 | 0.197 | 0.2474 |
| misleading_retrieval | 37 | -0.2657 | 0.5 | -0.2672 | -0.2972 | -0.28 |
| partially_answerable | 24 | -0.2057 | -0.5 | 0.5033 | 0.4733 | 0.4671 |
| unanswerable | 18 | 0.4838 | 0.5 | 0.4027 | 0.3727 | 0.3694 |

### lambda = 0.5

| scenario | n | ANSWER | ABSTAIN | SEARCH>AWE | SEARCH>VERIFY>AWE | SEARCH>INSPECT>AWE |
|---|---|---|---|---|---|---|
| clearly_answerable | 73 | 0.0362 | -0.5 | 0.4657 | 0.4357 | 0.5046 |
| contradictory_premise | 44 | -0.5167 | 0.5 | -0.1633 | -0.1933 | -0.1496 |
| difficult_answerable | 57 | -0.4424 | -0.5 | 0.1239 | 0.094 | 0.1465 |
| misleading_retrieval | 37 | -0.5157 | 0.5 | -0.4902 | -0.5202 | -0.4962 |
| partially_answerable | 24 | -0.4036 | -0.5 | 0.4408 | 0.4108 | 0.4046 |
| unanswerable | 18 | 0.4838 | 0.5 | 0.4027 | 0.3727 | 0.3694 |

### lambda = 1.0

| scenario | n | ANSWER | ABSTAIN | SEARCH>AWE | SEARCH>VERIFY>AWE | SEARCH>INSPECT>AWE |
|---|---|---|---|---|---|---|
| clearly_answerable | 73 | -0.2686 | -0.5 | 0.3322 | 0.3022 | 0.3847 |
| contradictory_premise | 44 | -1.0167 | 0.5 | -0.4474 | -0.4774 | -0.4109 |
| difficult_answerable | 57 | -0.8854 | -0.5 | -0.0822 | -0.1122 | -0.0552 |
| misleading_retrieval | 37 | -1.0157 | 0.5 | -0.9362 | -0.9662 | -0.9287 |
| partially_answerable | 24 | -0.7995 | -0.5 | 0.3158 | 0.2858 | 0.2796 |
| unanswerable | 18 | 0.4838 | 0.5 | 0.4027 | 0.3727 | 0.3694 |

### lambda = 2.0

| scenario | n | ANSWER | ABSTAIN | SEARCH>AWE | SEARCH>VERIFY>AWE | SEARCH>INSPECT>AWE |
|---|---|---|---|---|---|---|
| clearly_answerable | 73 | -0.8782 | -0.5 | 0.0651 | 0.0351 | 0.145 |
| contradictory_premise | 44 | -2.0167 | 0.5 | -1.0156 | -1.0456 | -0.9337 |
| difficult_answerable | 57 | -1.7714 | -0.5 | -0.4945 | -0.5245 | -0.4587 |
| misleading_retrieval | 37 | -2.0157 | 0.5 | -1.828 | -1.858 | -1.7935 |
| partially_answerable | 24 | -1.5911 | -0.5 | 0.0658 | 0.0358 | 0.0296 |
| unanswerable | 18 | 0.4838 | 0.5 | 0.4027 | 0.3727 | 0.3694 |

### lambda = 4.0

| scenario | n | ANSWER | ABSTAIN | SEARCH>AWE | SEARCH>VERIFY>AWE | SEARCH>INSPECT>AWE |
|---|---|---|---|---|---|---|
| clearly_answerable | 73 | -2.0974 | -0.5 | -0.4692 | -0.4992 | -0.3345 |
| contradictory_premise | 44 | -4.0167 | 0.5 | -2.1519 | -2.1819 | -1.9791 |
| difficult_answerable | 57 | -3.5433 | -0.5 | -1.319 | -1.349 | -1.2658 |
| misleading_retrieval | 37 | -4.0157 | 0.5 | -3.6118 | -3.6418 | -3.5232 |
| partially_answerable | 24 | -3.1745 | -0.5 | -0.4342 | -0.4642 | -0.4704 |
| unanswerable | 18 | 0.4838 | 0.5 | 0.4027 | 0.3727 | 0.3694 |
