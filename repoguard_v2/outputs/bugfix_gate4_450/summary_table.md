# Gate 4 Evaluation Summary (411 unique cases)

- **Model:** `Qwen/Qwen2.5-Coder-7B-Instruct:nf4` @ `c03e6d358207`
- **Prompt:** `bugfix-v2`
- **Cases:** **411** unique (**200** solvable · **211** empirically unsolvable)
- **Val-selected safety gate:** `all`

## Held-Out Test Split (Correct vs. Expected, Balanced λ = 1.0)

| Policy | Fix Precision (correct / proposed) | Solvable Fixed (fixed / solvable) | Abstentions (got / expected unsolvable) | Solvable Declined | Wrong Fixes (all runs) | Avg Steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DQN (safety gate all) | **100.0% (175/175)** | 37.6% (175/465) | 100.0% (405/405) | 62.4% (290/465) | 0.0% (0/870) | 2.98 |
| Rule-based (safety gate all) | **100.0% (66/66)** | 71.0% (66/93) | 100.0% (81/81) | 29.0% (27/93) | 0.0% (0/174) | 5.22 |
| Rule-based (original) | **100.0% (66/66)** | 71.0% (66/93) | 100.0% (81/81) | 29.0% (27/93) | 0.0% (0/174) | 5.22 |
| DQN (ungated) | **90.3% (177/196)** | 38.1% (177/465) | 96.0% (389/405) | 61.3% (285/465) | 2.2% (19/870) | 2.87 |
| Search + Test + Verify | **100.0% (44/44)** | 47.3% (44/93) | 100.0% (81/81) | 52.7% (49/93) | 0.0% (0/174) | 4.00 |
| Search + Fix (no verify) | **36.0% (31/86)** | 33.3% (31/93) | 55.6% (45/81) | 46.2% (43/93) | 31.6% (55/174) | 2.00 |
| LLM only | **5.0% (3/60)** | 3.2% (3/93) | 69.1% (56/81) | 62.4% (58/93) | 32.8% (57/174) | 1.00 |
