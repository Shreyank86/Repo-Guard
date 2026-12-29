# Gate 4 Evaluation Summary (411 unique cases)

- **Model:** `Qwen/Qwen2.5-Coder-7B-Instruct:nf4` @ `c03e6d358207`
- **Prompt:** `bugfix-v2`
- **Cases:** **411** unique (**200** solvable · **211** empirically unsolvable)
- **Val-selected safety gate:** `all`

## Disclosure

The runtime `verify_pass` safety gate idea was added after inspecting earlier (fallback-affected) Gate 3 test results. The balanced validation selection rule — scoring each checkpoint and gate candidate as `(mean reward on solvable cases + mean reward on unsolvable cases) / 2` and excluding episode 0 — was also introduced after inspecting the earlier Gate 4 test results and observing that 2 of 5 standard-split seeds collapsed to always-abstain at episode 0 on the `itsdangerous`-skewed validation split (`itsdangerous` has 0/31 solvable cases in the saved Gate 4 outcomes due to pytest collection/import errors: 80 visible and 66 hidden slots).

## Held-Out Test Split (Correct vs. Expected, Balanced λ = 1.0)

| Policy | Fix Precision (correct / proposed) | Solvable Fixed (fixed / solvable) | Abstentions (got / expected unsolvable) | Solvable Declined | Wrong Fixes (all runs) | Avg Steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DQN (val-selected gate) | **100.0% (315/315)** | 67.7% (315/465) | 100.0% (405/405) | 32.3% (150/465) | 0.0% (0/870) | 4.09 |
| Rule-based (safety gate all) | **100.0% (66/66)** | 71.0% (66/93) | 100.0% (81/81) | 29.0% (27/93) | 0.0% (0/174) | 5.22 |
| Rule-based (original) | **100.0% (66/66)** | 71.0% (66/93) | 100.0% (81/81) | 29.0% (27/93) | 0.0% (0/174) | 5.22 |
| DQN (ungated) | **85.0% (313/368)** | 67.3% (313/465) | 90.1% (365/405) | 29.5% (137/465) | 6.3% (55/870) | 3.90 |
| Search + Test + Verify | **100.0% (44/44)** | 47.3% (44/93) | 100.0% (81/81) | 52.7% (49/93) | 0.0% (0/174) | 4.00 |
| Search + Fix (no verify) | **36.0% (31/86)** | 33.3% (31/93) | 55.6% (45/81) | 46.2% (43/93) | 31.6% (55/174) | 2.00 |
| LLM only | **5.0% (3/60)** | 3.2% (3/93) | 69.1% (56/81) | 62.4% (58/93) | 32.8% (57/174) | 1.00 |
