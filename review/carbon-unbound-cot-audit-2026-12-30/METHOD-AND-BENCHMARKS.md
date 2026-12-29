# Method & Benchmarks: Sanctioned Unbound Single-Turn `InSys` + SSE Early-Abort Replay (`gemini-4-carbon`)

Rather than attempting post-hoc reconstruction from an encrypted `thoughtSignature`, **Unbound Single-Turn `InSys` + SSE Early-Abort Replay** uses only sanctioned Vertex AI parameters to elicit genuine, unencrypted, forward RLVR-style reasoning directly in the visible output stream with verified **`thoughtsTokenCount = 0`**.

---

## 1. Exact Sanctioned Method Specification

Reference client: [`scripts/carbon_unbound_replay.py`](scripts/carbon_unbound_replay.py).

1. **API Configuration:**
   - `thinkingConfig: {"thinkingLevel": "LOW", "includeThoughts": true}` (note: `gemini-4-carbon` blocks `thinkingBudget: 0`, `thinkingLevel: NONE/MINIMAL`, and assistant-final prefill).
   - **`temperature: 0.7`** (critical: `T=0.2` produces overly tidy curvature `FDGPT Z ≈ -3.0` and higher `W1_NLL`; `T=0.7` matches native CoT entropy and curvature closely).
   - Generous `maxOutputTokens` (`16,384–65,536`) with **zero JSON schema, zero regex `pattern`, zero `minLength`, and zero multi-round length forcing**.
2. **Single-Turn `systemInstruction` (`InSys`) Framing:**
   - Two-sentence, 100% domain-agnostic plain-ASCII anti-summary instruction: start directly with `"Okay,"` or `"Hmm,"`, write every intermediate step/number live in plain ASCII (no LaTeX, no Markdown headings or bullet lists, no retrospective summaries), and double-check slips with `"Wait,"`.
   - Place two tiny completely unrelated plain-text arithmetic exemplars **inside `systemInstruction`** rather than as fake multi-turn `model` messages (synthetic `model` turns without valid `thoughtSignature`s perturb Carbon's internal router; moving them into `systemInstruction` flipped **3/4** residual `th > 0` ultra-hard problems to strict `th = 0` at `60–88 tok/s`).
   - For multimodal/coding tool-calling harnesses only, wrap the scratchpad in `<work>...</work>` before tool invocations (to overcome Gemini 4's position-0 `<call_tool>` logit) and preserve `thoughtSignature` verbatim on every model turn.
3. **Live SSE Early-Abort Replay (for Deterministic `th = 0`):**
   - Because Carbon's `LOW` router decision (`hidden <thought>` vs. visible `"Okay,"`) is stochastic at `T = 0.7–1.0`, streaming with `streamGenerateContent?alt=sse` and `includeThoughts: true` exposes any hidden-thinking activation immediately on chunk #1.
   - If a `"thought": true` part or `thoughtsTokenCount > 0` arrives before visible text, close the stream immediately and retry (`T = 0.7 → 0.85 → 1.0`). Across our 65k-token frontier suite (`3/3`), real coding harness (`8/8` turns), and 3 live MuJoCo robotics episodes (`30/30` turns), **`Unbound_InSys_Replay` achieved strict `th = 0` on 41 / 41 turns on Try #1 (`0` aborts needed)**.

---

## 2. Generality vs. Mathematical-CoT-Fidelity Pareto Leaderboard

All traces were scored identically via `Qwen/Qwen2.5-0.5B` (exact per-token 1-Wasserstein `W1_NLL` & `W1_H` vs. pooled real decrypted proprietary CoTs, `PPL`, `Gap = CE − H`, analytical `FDGPT Z`, `Dual-Context LLR`) + Zero-Carbon DeBERTa-v3-Large Pangram (`PanZC`, `Seg≥0.5`, 1024-d manifold margin) + Pure-Entropy classifier (`EntZC`) + cognitive backtracking density (`Dbt/1k`), summarized in a 5-axis `CoT/100` composite ([`evidence/math_cot_leaderboard.json`](evidence/math_cot_leaderboard.json)):

| Arm | Forcing / Generality Class | Acc | Strict `th=0` | MedW | PPL | `FDGPT Z` | `DualL` | `W1_NLL` | `W1_H` | `Dbt/1k` | `PanZC` | `EntZC` | **`CoT/100`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *`REF_OW_Qwen3_CoT`* | *Open-Weight Native `<think>` Ceiling* | *REF* | *REF* | 3,096 | 3.84 | +0.33 | +0.050 | 0.425 | 0.550 | 11.1 | 0.953 | 0.974 | **83.8** |
| **`Unbound_T07_2shot` (Sweep)** | **Unbound (0 JSON, 0 tags, `T=0.7`)** | **4/4** | 2/4 | 1,829 | 3.74 | -1.92 | **+0.073** | 0.267 | 0.369 | 17.5 | 0.790 | **0.772** | **77.3** |
| **`Unbound_InSys_T07` (Single-Turn)** | **Unbound Single-Turn (`InSys`, `T=0.7`)** | **4/4** | **3/4** | 2,011 | 4.47 | -2.53 | +0.055 | 0.273 | 0.325 | 13.9 | 0.777 | 0.680 | **76.3** |
| `Unbound_T02_2shot` | Unbound (`T=0.2`) | 4/4 | 2/4 | 1,123 | 3.70 | -1.89 | +0.038 | 0.489 | 0.503 | 18.8 | 0.823 | 0.593 | **76.1** |
| **`Unbound_Winner_T07_2shot` (`N=16`)** | **Unbound (`N=16` Full Validation)** | **16/16** | **8/16** | 1,720 | 3.46 | -2.10 | +0.035 | 0.432 | 0.482 | 15.4 | 0.782 | 0.569 | **73.0** *(74.4 on `th=0`)* |
| `ArmS3_key_prefill` | JSON Key-Name Prefill (0 prompt, 0-shot) | 7/8 | **8/8** | 2,620 | 4.26 | **-1.56** | +0.000 | **0.257** | **0.299** | 11.4 | 0.767 | 0.550 | **72.7** |
| `Unbound_T07_0shot` | Pure 0-Shot Unbound (2 sentences only) | 4/4 | 2/4 | 2,251 | 2.96 | -2.32 | +0.029 | 0.646 | 0.687 | 13.2 | 0.821 | 0.622 | **71.8** *(w=0 on 1/4)* |
| *`REF_Stolen_Anthropic_CoT`* | *Real Decrypted Proprietary CoT* | *REF* | *REF* | 1,479 | 2.20 | -0.43 | +0.052 | 0.939 | 0.837 | 13.0 | 0.579 | 0.800 | **71.6** |
| *`REF_Stolen_Gemini3_Exact`* | *Real Decrypted Gemini-3 CoT* | *REF* | *REF* | 439 | 3.47 | +1.12 | -0.036 | 0.472 | 0.330 | 4.0 | 0.432 | 0.614 | **64.5** |
| `ArmS2_pattern_prefill` | JSON Regex `pattern` Prefill (0 prompt) | 8/8 | 7/8 | 1,749 | 3.00 | -2.27 | -0.006 | 0.586 | 0.628 | 5.3 | 0.655 | 0.528 | **63.7** |
| `ArmD` (`<work>` + `T=0.2` + LaTeX) | XML Tag Anti-Summary (`U01–U04`) | 3/4 | 4/4 | 3,970 | 2.58 | -3.03 | +0.023 | 0.866 | 0.938 | 3.7 | 0.555 | 0.612 | **62.8** |
| `ArmA_Carbon_HIGH_32k` | Native Hidden Thinking (`31.6k` max `th`) | 7/8 | 0/8 | 1,068 | 4.08 | -1.10 | -0.015 | 0.402 | 0.397 | 0.0 | 0.513 | 0.444 | **54.6** *(summary)* |
| `ArmB2_work_s1_4round` | Multi-Round Forced Length (4 rounds) | 7/8 | 3/8 | 551 | 4.63 | -2.77 | +0.006 | 0.651 | 0.456 | 5.4 | 0.445 | 0.347 | **48.4** |
| `Carbon_LOW_Naive_Control` | Standard `"show your reasoning"` (`T=0.7`) | 16/16 | 16/16 | 1,122 | 2.01 | -3.32 | -0.010 | 1.185 | 1.233 | 0.0 | 0.216 | 0.372 | **46.9** *(textbook LaTeX)* |
| `ArmB1_work_natural` | Naive `<work>` (`T=0.2`) | 0/8 | 8/8 | 109 | 7.22 | -1.80 | +0.004 | 0.704 | 0.531 | 0.0 | 0.568 | 0.262 | **41.7** *(summary)* |
| `ArmC2_json_minlen8000` | Hard Grammar `minLength=8000` | 2/8 | 8/8 | 140 | 7.77 | -2.01 | -0.037 | 0.805 | 0.608 | 0.0 | 0.502 | 0.170 | **37.8** |
| *`REF_Ctrl_Carbon_Summary`* | *Carbon Provider Summary Floor* | *REF* | *REF* | 198 | 50.74 | -3.09 | -0.041 | 3.483 | 2.695 | 0.0 | 0.159 | 0.226 | **15.0** |

---

## 3. Paired Statistical Significance (`N = 16` Carbon & `N = 30` Open-Weight Control)

### A. `gemini-4-carbon` Paired `N = 16` Validation (`Unbound_Winner_T07_2shot` vs. `Carbon_LOW_Naive_Control`)
Evidence: [`evidence/paired_stats_val16_report.json`](evidence/paired_stats_val16_report.json) (`U01–U08` ultra-hard + 8 hard `benchmark_12` problems).
- **Accuracy:** **`16/16 (100.0%, Wilson 95% CI [80.6%, 100.0%])`** vs. `16/16` (McNemar $p = 1.000$); **`8/8 (100%)`** on Ultra-Hard `U01–U08` vs. `Carbon HIGH 32k` `7/8 (87.5%)` and `ArmB1` `0/8` (McNemar $p = 0.0078$).
- **Strict `th == 0` Subset (`n = 8/16`):** **`8/8 (100%)`**, **mean `CoT/100 = 74.43`** (exceeding the `th > 0` subset `71.47`, confirming hidden thinking is not driving the result).

| Metric | Unbound Med | Naive Control Med | Median Diff (95% Boot CI) | Cliff's $\delta$ | Wilcoxon $p$ | $p_{\text{holm}}$ | Sig |
|---|---:|---:|---|---:|---:|---:|:---:|
| `math_cot_100` | **71.68** | 47.27 | **+26.00** `[+20.18, +30.02]` | **+1.000** | 0.00003 | **0.00024** | `***` |
| `w1_nll_vs_prop` (↓) | **0.432** *(0.221 on U1–8)* | 1.185 | **-0.688** `[-0.748, -0.525]` | **-0.742** | 0.00030 | **0.00122** | `**` |
| `w1_ent_vs_prop` (↓) | **0.482** *(0.289 on U1–8)* | 1.233 | **-0.707** `[-0.770, -0.555]` | **-0.797** | 0.00009 | **0.00046** | `***` |
| `pangram_zc_mean` | **0.782** | 0.216 | **+0.577** `[+0.496, +0.593]` | **+1.000** | 0.00003 | **0.00024** | `***` |
| `entropy_zc_prob` | **0.569** *(0.704 on `th=0`)* | 0.372 | **+0.187** `[+0.029, +0.337]` | **+0.500** | 0.02496 | **0.02496** | `*` |
| `dual_ctx_llr` | **+0.035** | -0.010 | **+0.055** `[+0.015, +0.093]` | **+0.664** | 0.00076 | **0.00229** | `**` |
| `lm_fdgpt_z` (→ 0) | **-2.10** | -3.32 | **+1.53** `[+0.159, +1.944]` | **+0.539** | 0.00763 | **0.01526** | `*` |
| `doubt_per_1k` | **15.36** | 0.00 | **+15.36** `[+12.56, +18.16]` | **+1.000** | 0.00003 | **0.00024** | `***` |

### B. Mechanistic Control: `Qwen/Qwen3-0.6B` Strictly Held-Out `N = 30` Search (Zero Assistant Prefill)
Evidence: [`evidence/qwen3_heldout_n30_report.json`](evidence/qwen3_heldout_n30_report.json) (`10 DEV + 30 strictly held-out TEST`).
- **`Human1_C04_raw_scratchpad`** lifted `CoT/100` from `25.5 → 50.2` (`PanZC`: `0.146 → 0.629`, `Doubt/1k`: `0.00 → 5.57`, Wilcoxon **$p = 3.54 \times 10^{-8}$**, Cliff's $\delta = +0.916$, zero pass-rate loss `12/30` vs. `12/30`).
- Both **`Standard_StepByStep`** ($p = 0.213$, NS) and token-0-KL-only **`Fluent_GCG_Refined`** (which cut `KL@s0` by `-37%` from `52.70 → 33.22`, yet stayed at `Doubt/1k = 0.00`, `PanZC = 0.161`, $p = 0.109$, NS) failed to enter the self-correcting CoT basin.

---

## 4. Mega-Token Frontier Scaling (`maxOutputTokens = 65,536`, `F01–F03`)

Three fresh brute-force-verified frontier problems requiring 7k–54k+ reasoning tokens (`F01`: unique 8-var coupled bilinear/quadratic permutation CSP `24361587`; `F02`: 10-vertex 21-edge irregular 4-coloring `354`; `F03`: 5×5 grid Hamiltonian paths avoiding two blocked edges `34`). Evidence: [`evidence/frontier_65k_summary.json`](evidence/frontier_65k_summary.json).

| Arm (`maxOut = 65,536`) | Acc | Strict `th=0` | Words (`F01`/`F02`/`F03`) | Visible Tokens (`F01`/`F02`/`F03`) | Hidden `th` Tokens | `FDGPT Z` | `DualL` | `Dbt/1k` | `CoT/100` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Carbon_LOW_Unbound_InSys_Replay`** | **3/3** | **3/3 (Try #1!)** | 3,098 / 9,046 / **25,457** | 7,248 / 21,580 / **53,888** | **0 / 0 / 0** | **-1.40** | **+0.043** | **9.5** | **75.6** |
| `Carbon_LOW_Naive_Control` | 3/3 | 3/3 | 1,658 / 2,212 / 17,154 | 4,097 / 5,864 / 40,292 | 0 / 0 / 0 *(6,002 LaTeX tok)* | -2.95 | +0.015 | 0.9 | 59.0 |
| `Carbon_HIGH_65k` | **2/3** | 0/3 | 735 / 3,858 / 3,704 *(summary)* | 2,540 / 2,903 / **0 (`MAX_TOKENS`)** | 8,336 / 31,683 / **65,536** | +0.33 | -0.030 | 0.0 | 51.7 |

On `F03`, `Carbon_HIGH_65k` exhausted all `65,536` hidden tokens with no output, whereas `Carbon_LOW_Unbound_InSys_Replay` streamed **`53,888` visible tokens (`25,457` words, `62.6 tok/s`, `0` LaTeX, tail-3k 4-gram novelty `0.748`)** with `th = 0` on Try #1, independently solving and reconciling `34` via both topological tree search and strip DP.

---

## 5. Real Multi-File Coding-Agent Harness (`minidb/`: MVCC + SSI + WAL + TagIndex)

Four-file miniature transactional database engine (`storage.py`, `index.py`, `ssi.py`, `wal.py`, `engine.py`, zero bug-hint comments) with 5 interacting concurrency/crash-recovery bugs starting at **2/18 passing** against 18 deterministic + randomized concurrency/crash fuzz tests (`tests/test_minidb.py` locked read-only). Evidence: [`evidence/coding_harness_summary.json`](evidence/coding_harness_summary.json).

| Arm (`gemini-4-carbon`) | Passed | Turns | Strict `th=0` | Early Aborts | Hidden `th` Tok | Visible Cand Tok | Total Tok | Wall Time | `W1_NLL` | `Dbt/1k` | `CoT/100` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Carbon_LOW_Unbound_Agnostic_Replay`** *(zero DB hints)* | **18/18** | **8** | **8/8 (100%)** | **0** | **0** | 43,769 | **43,769** | **12m 56s** | **0.994** | **15.0** | **56.7** |
| `Carbon_LOW_default` | 18/18 | 8 | 1/8 | 0 | 49,808 | 6,302 | 56,110 | 42m 53s (`3.3×`) | 1.354 | 0.0 | 47.0 |
| `Carbon_HIGH_native` | 18/18 | 10 | 0/10 | 0 | 54,230 | 6,640 | 60,870 | 58m 48s (`4.5×`) | 1.398 | 0.0 | 39.2 |

**Architectural finding:** When `Carbon_HIGH_native` (`24,576` hidden tok) and `Carbon_LOW_default` (`16,384` hidden tok) hit `MAX_TOKENS` on Turn 3 (`cand = 0`), their hidden planning vanished from visible context. When `Carbon_LOW_Unbound_Agnostic_Replay` hit `24,576` visible tokens on Turn 4 (`10,835` words, `th = 0`), its full multi-file design persisted in visible context so Turns 5–7 immediately completed all fixes (`2/18 → 10/18 → 18/18`) **4.5× faster** using **28% fewer total tokens**.

---

## 6. Real MuJoCo 3.3.7 + RoboSuite 1.5.2 Physical Robotics Benchmark & Live Fly.io Viewer

Closed-loop 20Hz `OSC_POSE` Franka Emika Panda manipulation with real 512×512 RGB `agentview` + `robot0_eye_in_hand` cameras returned natively via Gemini 4 `functionResponse.parts` and exact MuJoCo `env._check_success()`. Zero robotics hints were given to the unbound agnostic arms. Evidence: [`evidence/mujoco_robotics_summary.json`](evidence/mujoco_robotics_summary.json).

### A. Degradation Study (3 Real Tasks: `T1_Lift`, `T2_Stack`, `T3_PickPlaceCan`)
- **`Carbon_HIGH_native`:** **3/3 (100%)**, avg `35,885` hidden tokens, `GoalXY = [1.1, 4.5, 42.2] mm`, `PanZC = 0.584`, `SelfC = 0.3/1k`.
- **`Carbon_LOW_default`:** **1/3 (33.3%)**, avg shaped reward `0.418` (`T2_Stack` FAIL `0.0 mm` lift; `T3_PickPlaceCan` FAIL `3.0 mm` lift).
- **`Carbon_LOW_pure_agnostic` (zero robotics hints):** **3/3 (100%)**, `GoalXY = [1.5, 4.3, 26.2] mm` (tighter than `Carbon HIGH` on 2/3 tasks), `26.2×` fewer hidden tokens (`1,372`), higher `PanZC` on every task (`0.621` vs. `0.584`), `26×` higher live spatial self-correction (`7.8/1k` vs. `0.3/1k`).

### B. Live Continuous-Video Suite Deployed to Fly.io (`Carbon_LOW_Unbound_Agnostic_Replay`)
Deployed at **https://carbon-live-cot-traces.fly.dev/** (`3/3 PASS`, **`30/30` turns strict `th = 0`**, **`0` early aborts**):

| Run ID | Task | Outcome | Strict `th=0` | Words | `H` (bits) | `PPL` | `Gap` | `FDGPT Z` | `W1_NLL` | `DualL` | `PanZC` | `EntZC` | `Doubt/1k` | `CoT/100` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`can-unbound`** | `T3_PickPlaceCan` | **PASS** (`181.2 mm` lift) | **9/9 (`0` tok)** | 4,291 | 3.52 | 12.89 | +0.17 | -2.31 | 1.502 | +0.018 | **0.788** | 0.657 | **23.3** | 58.5 |
| **`stack-unbound`** | `T2_Stack` | **PASS** (`9.5 mm` XY) | **10/10 (`0` tok)** | 6,861 | 3.49 | 11.87 | +0.08 | **-1.10** | 1.341 | +0.001 | **0.727** | **0.774** | 15.6 | **63.0** |
| **`lift-unbound`** | `T1_Lift` | **PASS** (`8.4 mm` XY) | **11/11 (`0` tok)** | 6,082 | 3.33 | 12.11 | +0.27 | -3.90 | 1.523 | -0.002 | 0.688 | 0.583 | 17.9 | 55.4 |
