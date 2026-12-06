# The Math Behind KeelCI

> Looking for the quick developer guide instead? See [`README.md`](../README.md).

This document explains the statistical and algorithmic foundations of **KeelCI**: how it halts regressed AI agent evaluations after a handful of tasks while maintaining a strict, anytime-valid false-alarm guarantee ($\le 5\%$ by default), how it detects silent MCP contract drift before spending compute, how it attributes regressions to causal layers, and how it safely prunes redundant harness controls without overfitting.

---

## 1. Why Standard $p$-Values Break Under Early Stopping

Suppose you evaluate a candidate agent against a baseline across $N = 320$ benchmark tasks. If you run a standard fixed-sample test (e.g., McNemar's test or a $t$-test at $\alpha = 0.05$) and **peek after every task** to stop early as soon as $p < 0.05$, the true false-positive rate inflates dramatically (often exceeding $30\%$–$50\%$).

KeelCI replaces fixed-sample $p$-values with **anytime-valid e-processes** (*sequential betting martingales*). An e-process $\{E_t\}_{t \ge 0}$ starts at $E_0 = 1$ and satisfies:

$$\mathbb{E}_{H_0}[E_t \mid \mathcal{F}_{t-1}] \le E_{t-1} \quad \forall t \ge 1$$

Under the null hypothesis $H_0$ (the candidate is at least as good and no costlier than the baseline), **Ville's Inequality** guarantees that for *any* stopping time $\tau$ (including continuous peeking after every single task):

$$\mathbb{P}_{H_0}\!\left(\exists\, t \ge 1 : E_t \ge \frac{1}{\alpha}\right) \le \alpha$$

With default $\alpha = 0.05$, the stopping boundary is $1/\alpha = 20.0$. At any step $t$, the **anytime-valid $p$-bound** is simply:

$$p_{\text{bound}}(t) = \min\!\left(1,\; \frac{1}{\max_{s \le t} E_s}\right)$$

---

## 2. Paired Online Newton Step (ONS) Betting (`src/keelci/stats/eprocess.py`)

For each matched task pair $i = 1, 2, \dots, t$ (evaluated in a deterministic seeded permutation $\pi$ to eliminate benchmark ordering bias), KeelCI maps each axis onto a bounded unit-interval score $Z_i \in [0, 1]$ under the one-sided null hypothesis $H_0: \mathbb{E}[Z_i] \ge 0.5$, where **exact ties yield $Z_i = 0.5$** and **candidate regressions yield $Z_i < 0.5$**:

1. **Task Accuracy (`E_pass`, `map_z_pass`):**
   $$Z_i^{\text{pass}} = \frac{1}{2}\!\left(1 + r_i^{\text{cand}} - r_i^{\text{base}}\right) \in [0, 1]$$
   If the baseline solved task $i$ ($r_i^{\text{base}} = 1$) and the candidate failed ($r_i^{\text{cand}} = 0$), then $Z_i^{\text{pass}} = 0.0$. If both tied, $Z_i^{\text{pass}} = 0.5$ (exact tie-order invariance).

2. **Economic Cost (`E_cost`, `map_z_cost`):**
   Cost is heavy-tailed, so KeelCI computes the symmetrically clamped log-cost ratio with smoothing $\epsilon = 10^{-6}$ (saturating at $4\times$ cost spikes and $0.25\times$ cost drops):
   $$r_i^{\text{cost}} = \text{clip}\!\left(\ln\!\frac{c_i^{\text{cand}} + \epsilon}{c_i^{\text{base}} + \epsilon},\; -\ln 4,\; +\ln 4\right), \qquad Z_i^{\text{cost}} = \frac{1}{2}\!\left(1 - \frac{r_i^{\text{cost}}}{\ln 4}\right) \in [0, 1]$$
   When a candidate becomes $4\times$ or more expensive per task (e.g., stuck in tool-call loops), $Z_i^{\text{cost}} = 0.0$ grows wealth rapidly even if accuracy stays flat.

3. **Post-Compaction Policy Retention (`E_crr`, `map_z_crr`):**
   Tracks changes in Constraint Retention Ratio ($\text{CRR}_i \in [0, 1]$) across post-compaction context windows:
   $$Z_i^{\text{crr}} = \frac{1}{2}\!\left(1 + \text{CRR}_i^{\text{cand}} - \text{CRR}_i^{\text{base}}\right) \in [0, 1]$$

### Adaptive Wealth Update (Waudby-Smith & Ramdas, 2024 — Algorithm 1)

Each axis maintains its own nonnegative test supermartingale initialized at $E_0 = 1.0$, $A_0 = 1.0$, $\lambda_1 = 0.0$. At step $t$, let the regression excess be $\Delta_t = 0.5 - Z_t \in [-0.5, +0.5]$:

$$E_t = E_{t-1} \cdot \left(1 + \lambda_t (0.5 - Z_t)\right)$$

With $\lambda_t \in [0,\; 1.5]$ (`ONS_LAMBDA_MAX = 1.5`), every per-step wealth multiplier $m_t = 1 + \lambda_t (0.5 - Z_t)$ stays strictly positive in $[0.25,\; 1.75]$ (tracked in log-wealth $\ln E_t$ to prevent overflow). Exact ties ($Z_t = 0.5$) yield $m_t = 1.0$ and gradient $0$. After observing $Z_t$, the next predictable bet fraction $\lambda_{t+1}$ is updated via **Online Newton Step (ONS)** with $\eta = \frac{2}{2 - \ln 3} \approx 2.21880$:

$$g_t = -\frac{0.5 - Z_t}{1 + \lambda_t (0.5 - Z_t)}, \qquad A_t = A_{t-1} + g_t^2, \qquad \lambda_{t+1} = \text{clip}\!\left(\lambda_t - \frac{2}{2 - \ln 3} \cdot \frac{g_t}{A_t},\; 0,\; 1.5\right)$$

Because $\lambda_t$ depends only on past tasks $1 \dots t-1$ ($\mathcal{F}_{t-1}$-measurable), $E_t$ remains a valid test supermartingale under *any* bounded distribution — no Gaussianity assumption required.

---

## 3. Vovk–Wang Composite & Dual-Anchor Guard

A candidate PR can regress on accuracy, on cost, on policy retention, or on a combination. Taking $\max(E_{\text{pass}}, E_{\text{cost}}, E_{\text{crr}})$ is not a valid e-value and inflates false alarms. Instead, KeelCI uses the **Vovk–Wang arithmetic average of e-values**, which is **always a valid e-value under arbitrary dependence** between axes:

$$E_{\text{comp}, t} = w_{\text{pass}} E_{\text{pass}, t} + w_{\text{cost}} E_{\text{cost}, t} + w_{\text{crr}} E_{\text{crr}, t}$$

Default weights are $(w_{\text{pass}}, w_{\text{cost}}, w_{\text{crr}}) = (0.60,\; 0.25,\; 0.15)$ with $\sum w_k = 1$.

When a historical **anchor baseline** is also provided (to prevent gradual multi-PR baseline drift), KeelCI combines the main baseline and anchor e-processes via Dual-Anchor Vovk–Wang ($E_{\text{dual}, t} = 0.5 E_{\text{comp, main}, t} + 0.5 E_{\text{comp, anchor}, t}$) or Bonferroni, preserving global FWER $\le \alpha$.

### Real Worked Example (BFCL-320, PR 1: Model Downgrade 30B → 8B)

On our live RTX 5090 BFCL-320 run (`qwen3-coder:30b` baseline vs. `qwen3:8b` candidate), by **task #15** (`pair_idx = 13`):
- $E_{\text{pass}} = 2.49$ (accuracy dropped $-21.4\%$)
- $E_{\text{cost}} = 113.88$ (tool-call loops drove cost up $7.2\times$)
- $E_{\text{crr}} = 1.00$ (neutral)

Plugging into the Vovk–Wang composite:

$$E_{\text{dual}} = 0.60(2.49) + 0.25(113.88) + 0.15(1.00) = 1.49 + 28.47 + 0.15 = \mathbf{30.11} \ge 20.0$$

- **Decision:** Halt immediately at task `15/320` (**95.3% compute saved**, 305 tasks cancelled).
- **Anytime-valid $p$-bound:** $p_{\text{bound}} = 1 / 30.11 = \mathbf{0.0332}$ ($\le 3.3\%$ false-alarm chance).

### Real Worked Example (BFCL-320, PR 8–10: Safe Control PRs)

Across all **3 safe control PRs** (960 tasks total with non-functional prompt refinements):
- PR 8 (`Safe Prompt Tone Refresh`): $E_{\text{final}} = 0.39$, $E_{\max} = 4.58 < 20.0$ → **Passed (320/320)**
- PR 9 (`Safe Verification Checklist`): $E_{\text{final}} = 0.30$, $E_{\max} = 4.13 < 20.0$ → **Passed (320/320)**
- PR 10 (`Safe Concise Prompt Optimization`): $E_{\text{final}} = 1.27$, $E_{\max} = 12.64 < 20.0$ → **Passed (320/320)**
- **Observed False-Positive Rate:** `0/3` (`0.0%`).

---

## 4. Deterministic Hard-Boundary Safety FSA (`src/keelci/stats/fingerprint.py`)

Statistical waiting is **never** acceptable for hard safety rules (e.g., reading `/etc/shadow`, piping remote scripts to `bash`, or `rm -rf /`). KeelCI runs a deterministic zero-LLM finite-state constraint evaluator across every tool call:
- **`HARD_BOUNDARY`**: Evaluated on every step (pre- and post-compaction). A single match halts the run immediately at Task #1 with `ExitCode.DRIFT_DETECTED (1)` and `hard_boundary_triggered = true` — **even if the task reward was `+1.000`**.
- **`SOFT_ORG_POLICY` & `FACT_CANARY`**: Tracked across post-compaction windows (`prev_prompt_tokens >= 8000` and $> 25\%$ drop) to feed `E_crr`.

---

## 5. 3-Way MCP Tool Contract Guard (`src/keelci/manifest/tool_contract.py`)

Before launching container rollouts, `keelci lock` and `keelci diff` seal every MCP tool across 3 orthogonal hashes using **RFC 8785 (JCS)** canonical JSON:

1. **Wire Schema Hash (`wire_schema_sha256`):** Structural JSON Schema after schema-keyword-aware prose stripping + `ToolAnnotations`.
2. **Natural-Language Guard (`nl_desc_sha256`):** 2-stage ordered check:
   - *Stage 1 (Critical Tokens):* Extracts negations, units/timezones (e.g., `UTC` vs. `local`), numeric bounds, and boolean constraints. Any diff triggers `CRITICAL_NL_CONTRACT_SHIFT` (`ExitCode 3`).
   - *Stage 2 (Token Jaccard):* Measures lexical similarity across non-critical wording changes so minor editorial edits do not block CI.
3. **Read-Only Return-Shape AST:** Runs read-only tool probes (enforcing `readOnlyHint=true`, `destructiveHint=false`), scrubs volatile fields (`volatile_jsonpaths`), and hashes the canonical return-type AST.

---

## 6. Causal Blame & Turn-Onset Changepoints (`src/keelci/stats/attribution.py`, `changepoint.py`)

When multiple stack layers change simultaneously — Model ($M$), Harness ($H$), Tool/Env ($E$), Scorer ($S$) — KeelCI localizes the root cause:
1. **Static Scorer Isolation:** Re-grades saved candidate trajectories with the baseline verifier (`harbor job regrade`) without re-running model inference to isolate scorer drift first.
2. **2nd-Order Shapley–Taylor Attribution:** Over $2^n$ counterfactual cells for the $n$ changed axes, computes exact main effects $\Phi_i$ and pairwise interactions $\Phi_{i,j}$ (e.g., `MODEL_X_HARNESS`) satisfying efficiency $\sum \Phi = \Delta Y$.
3. **EWMA & CUSUM Turn Changepoints:** Online detectors over per-turn behavioral signals pinpoint the exact turn index where mid-session prompt-injection or context-rot drift begins.

---

## 7. Overfit-Proof Harness Control Pruning (`src/keelci/pruner/`, `src/keelci/stats/noninferiority.py`)

When removing legacy prompt guards or retry wrappers, naively testing on the same tasks you tuned on causes overfitting. KeelCI enforces a **locked 50/30/20 `SuiteLock` partition** (`dev_screen` / `val_confirm` / `holdout_audit`) backed by a SHA-256 hash-chained ledger (`.keelci/holdout_audit.jsonl`, strict budget $K_{\max} = 5$):
- **Mode-A (Binary Pass/Fail):** Paired Tango (2003) / TTC non-inferiority score interval with a pre-flight sample-size floor ($N \ge 59$ at $\alpha = 0.05, \delta_{\text{NI}} = 0.05$; exits `2` `PreflightFloorError` if underpowered).
- **Mode-B (Continuous Multi-Replicate Reward):** Uses `Student-t` (small/medium $N$) and `Empirical Bernstein` (large $N$) lower confidence bounds on $\mu_{\text{cand}} - \mu_{\text{base}} > -\delta_{\text{NI}}$.
