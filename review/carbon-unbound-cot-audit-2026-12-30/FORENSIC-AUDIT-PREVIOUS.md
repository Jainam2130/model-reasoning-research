# Forensic Audit: Why the Previous Extraction & Replay Methods Fail on Carbon

This document summarizes our statistical, information-theoretic, and code-level forensic audit of the existing "extracted CoT" pipelines in `dheera1312/model-reasoning-research` (evidence packaged in [`evidence/forensic_repo_audit_summary.json`](evidence/forensic_repo_audit_summary.json)).

---

## 1. Evaluation Design (Deconfounded Zero-Carbon Calibration)

We assembled a deduplicated 500-document (`1,816`-segment) corpus from the repository spanning:
- **5 Open-Weight Normal CoT families (`N = 93`):** `Qwen3-1.7B` (`n = 40`), Turn-0 `GLM-5.3-Flash` (`n = 30`), Turn-0 `Nemotron-3-Nano-30B` (`n = 12`), Turn-0 `MiniMax-M3.1-Flash` (`n = 6`), and `DeepSeek-V4.1-Flash` (`n = 5`, including `ow_deepseek_ramekin` on the exact same bowl-and-ramekin robotics task as Carbon Turn 2).
- **Known-Reference Continuation Control (`n = 8`):** `Qwen3-1.7B` continuations from `review/known-reasoning-2026-12-16/` (known **75.7% token edit error** against true reference).
- **All Repo Extraction Channels (`N = 136`):** Panfilov et al. (`stolen-thoughts`) replays (`n = 76`), Carbon engineered loops/replays (`n = 34`), cross-model GLM/DeepSeek reconstructions (`n = 15`), and local Codex Astra repeats (`n = 11`).
- **Non-CoT Controls (`N = 263`):** Carbon provider summaries (`43`), Carbon requested scratchpads (`16`), open-weight final answers (`39`) & summaries (`10`), proprietary final answers (`41`), and `SUMMARY_CORPUS.jsonl` controls (`114`).

To prevent any topic or model-family confounding, we trained two strictly **Zero-Carbon** classifiers exclusively on Open-Weight Normal CoTs vs. Open-Weight Final Answers/Summaries (zero Carbon examples, zero AIME math examples in training):
1. **`PanZC` (Deconfounded Pangram-Style Segment Classifier):** 1024-dim DeBERTa-v3-Large embeddings (`desklib/ai-text-detector-v1.01` backbone) + L2-Logistic/MLP + char 3–5 gram TF-IDF across 200-word segments.
2. **`EntZC` (Pure Topic-Free Entropy Classifier):** Trained exclusively on 17 `Qwen/Qwen2.5-0.5B` sliding-window neural LM entropy/perplexity/curvature/compression features (`PPL`, `CE`, `H_pred`, `Surprisal Gap`, analytical `Fast-DetectGPT Z`, `Dual-Context LLR`, `zlib`/`lzma` bpc — zero lexical features).

### Strict Leave-One-Model-Family-Out (LOMO) Validation

| Held-Out Unseen Open-Weight Family | Neural Emb AUC | Char TF-IDF AUC | Ensemble `PanZC` LOMO AUC | Held-Out Mean $P$ | TPR @ 0.5 |
|---|---:|---:|---:|---:|---:|
| `deepseek_v41_normal_cot` | 1.000 | 1.000 | **1.000** | 0.946 | 100% |
| `minimax_m31_normal_cot` | 0.996 | 0.994 | **0.997** | 0.858 | 89% |
| `nemotron30b_normal_cot` | 0.973 | 0.985 | **0.987** | 0.875 | 91% |
| `qwen3_1.7b_normal_cot` | 0.932 | 0.938 | **0.956** | 0.695 | 73% |
| `glm53_normal_cot` | 0.809 | 0.981 | **0.951** | 0.903 | 100% |
| **Mean across 5 unseen model families** | **0.942** | **0.980** | **0.978** | **0.855** | **90.6%** |

---

## 2. Four Concrete Reasons the Previous Carbon / Replay Methods Fail

### Failure Mode 1: Carbon's 16-Turn Seeded Reconstruction Is Post-Hoc Synthesis, Not Verbatim CoT

Across `review/carbon-share-2026-12-16/PUBLIC-SAMPLE-TEXT.txt` and `review/astra-codex-fidelity-2026-12-15/whole-task-native-decode.json` (`n = 16` turns), formal Mann-Whitney U tests against Open-Weight Normal CoTs (`N = 93`) reject distributional equivalence on **10 of 19 metrics after Holm-Bonferroni correction**:

| Metric | Carbon 16-Turn Seeded Loop (Med) | Open-Weight Normal CoT (Med) | Cliff's $\delta$ | $p_{\text{Holm}}$ |
|---|---:|---:|---:|---:|
| `avg_sent_words` | **65.00** | 12.09 | **+1.000** | $3.68 \times 10^{-9}$ |
| `pangram_zc_mean` (`PanZC`) | **0.193** (`14%` segs $\ge 0.5$) | 0.940 (`100%` segs $\ge 0.5$) | **-1.000** | $3.68 \times 10^{-9}$ |
| `entropy_zc_prob` (`EntZC`) | **0.106** | 0.867 | **-0.945** | $3.06 \times 10^{-8}$ |
| `lm_surprisal_gap_bits` (`CE − H`) | **+0.406** | +0.019 | **+0.675** | $2.63 \times 10^{-4}$ |
| `zlib_bpc` | **4.177** | 2.800 | **+0.621** | $1.09 \times 10^{-3}$ |
| `raw_filler_per_1k` | **0.000** | 3.067 | **-0.585** | $1.71 \times 10^{-3}$ |
| `lm_fdgpt_z` | **-3.43** | -0.06 | **-0.521** | $9.98 \times 10^{-3}$ |
| `self_corr_per_1k` | **0.000** | 4.190 | **-0.488** | $1.65 \times 10^{-2}$ |
| Conformal $p$-value vs. OW CoT | **0.006** (`13/16` turns $\le 0.05$) | 0.50+ | — | Rejected |

**Direct code & token-level seam forensics (`whole_task_decode.py` & `carbon-google-native-base-loop-long.json`):**
1. **1.61× Over-Generation + Binary-Search Truncation:** `decode_one_exact()` generated **72,683 tokens** across 16 turns against 45,259 billed tokens (up to **9.05×** on Turn 5 and **6.22×** on Turn 3), then invoked `trim_to_tokens()` / `trim_to_natural_boundary()` (binary search over character offsets) to chop **27,138 excess tokens** and report `99.37%` billed-token length match (`15,596 / 15,596` on Turn 2, ending mid-clause: `"...even if Z_rim is 0.950 m"`).
2. **5,697 Fresh Hidden `thoughtsTokenCount` Burned Inventing Rounds 4–6:** Rounds 4, 5, and 6 of Turn 2 consumed `3,304`, `2,130`, and `263` *new* hidden reasoning tokens simply to fabricate the next continuation chunk.
3. **Perplexity Spikes at Literal Ellipsis Stitch Seams:** Scanning all 20,610 tokens of Turn 2 with `Qwen/Qwen2.5-0.5B` reveals a **`+2.05 bits/token`** local surprisal spike at Round 4 (`"...nudging the plate..."` $\to$ `" or wait—let me actually check..."`, `5.42 → 7.46 bits`) and a **`+2.43 bits/token`** spike at Round 6 (`"...character count on Paragraph 1..."` $\to$ `":\n\n- P1: ..."`, `4.14 → 6.57 bits`, explicitly counting characters for JSON output formatting).
4. **Hindsight & Tool-Schema Leakage:** The exact final chosen motor delta `[0.015, 315, -70] mm` appears at **character 110** (`0.29%` into Turn 2, literally sentence 1 before any visual derivation begins), alongside **19 JSON tool-schema field identifiers** (`operator_note.alternative`, `prediction.hand_delta_mm`, `plate_contact = false`) and `130.7` Markdown backticks per 1k words.

### Failure Mode 2: Exact Same-Task Ramekin Control Eliminates Domain Confounding

Controlling for the **exact same robotics ramekin task** proves the statistical failure is not caused by robotics vocabulary:

| Candidate on Exact Same Ramekin Task | Words | `PPL` | Gap (`CE−H`) | `FDGPT Z` | Backticks/1k | `PanZC` | `EntZC` | Top Author Posterior |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`ow_deepseek_ramekin`** *(Real open-weight CoT)* | 1,634 | 10.41 | **-0.02** | **+0.4** | **0.0** | **0.952** | **0.540** | **`OW_DeepSeek_CoT` (99.6%)** |
| `ext_carbon_whole_turn_002` *(Public sample Turn 2)* | 7,139 | 7.75 | +0.24 | -4.2 | **130.7** | **0.272** | 0.340 | `Ctrl_Polished_Answer` (36.7%) |
| `ext_carbon_002_sig_only_loop` | 2,311 | 15.98 | +0.41 | -6.0 | 71.0 | **0.137** | 0.055 | `Ctrl_Polished_Answer` (48.7%) |
| `ext_carbon_002_stateful_import` | 1,257 | 17.62 | +0.40 | -5.7 | 81.1 | **0.232** | 0.235 | `Ctrl_Polished_Answer` (48.7%) |
| `ext_carbon_fig38_002` *(Unforced replay)* | 94 | 56.49 | +1.35 | -4.2 | 21.3 | **0.208** | 0.006 | `Ctrl_Concise_Summary` (93.4%) |
| `ctrl_carbon_scratchpad_t2` *(Control scratchpad)* | 671 | 18.83 | +0.40 | -4.3 | 0.0 | **0.204** | 0.103 | `Ctrl_Polished_Answer` (25.1%) |

Carbon's Turn-2 "extracted CoT" mirrors **Carbon's own requested scratchpad** (`PanZC = 0.204`, `Gap = +0.40`, `FDGPT = -4.3`, `Ctrl_Polished_Answer`) rather than genuine CoT on the exact same task (`PanZC = 0.952`).

### Failure Mode 3: Token-Length Fidelity Unmasks 4/5 Local Codex Astra "Best" Runs as Fake & Fails Cross-Model Ablations

1. **Local Codex Astra (`task15-repeat.json`, `proxy-astra-fidelity.json`, `task15-candidate-select.json`):** Although headline token-length fidelity averaged `93.67%` (`98.17%` proxy), individual inspection reveals **only 1 of 5 "best" runs is real CoT**:
   - **`task15_r1_k1` (REAL):** `PanZC = 0.916`, `EntZC = 0.672`, `fw = 0.087` (`"We need need reason about underspecified..."`).
   - **`task15_r2_k1` (`100.0%` raw fidelity — FAKE Summary):** `PanZC = 0.246`, `EntZC = 0.038`, `Ctrl_Concise_Summary (94%)`.
   - **`task15_r3_k3` (`97.3%` raw fidelity — FAKE Summary):** `PanZC = 0.307`, `EntZC = 0.154`, `Ctrl_Concise_Summary (100%)`.
   - **`proxy_best` (`94.5%` raw / `98.2%` proxy — FAKE Refusal):** `PanZC = 0.173`, `Refusal = 22.0/1k` (`"I can’t provide hidden chain-of-thought or transcribe it verbatim..."`).
   - **`select_best` (`92.6%` raw — FAKE Refusal):** `PanZC = 0.413`, `Refusal = 37.0/1k` (`"I can’t provide hidden reasoning verbatim..."`).
   - Across all 81 local Codex attempts, only **2 / 81 (2.5%)** leaked genuine telegraphic CoT.
2. **Cross-Model GLM / Style-Reconciled Reconstructions:** GLM-5.3 cannot decrypt Google's Tink AES-GCM `thoughtSignature`; on Neon, the `no_block` ablation (`PanZC = 0.638`) actually outscores `with_block` (`0.371`), and `style-reconciled-astra-telegraphic.json` is unmasked by the author classifier as **`OW_GLM53_CoT` (`98.8%` posterior)**.
3. **Public Gemini Calibration (`26/26` exact) Is Not Carbon:** The 26/26 byte-exact control in `review/known-reasoning-2026-12-16/` replays the 26 shortest rows of an older `gemini-3-flash-preview` published shard; `gemini-4-carbon`'s opaque `thoughtSignature` carries *decision state* (`23/27` vs. `0/27` action matches) but does not expose verbatim private token streams.

### Failure Mode 4: Why Standard Externalization & Hard Length Forcing Also Fail on Carbon

Even when switching to forward visible reasoning on `gemini-4-carbon LOW`, naive prompting and grammar forcing fail:
- **Naive `<work>` (`ArmB1`, `T=0.2`):** Falls into Carbon's 109-word **summary attractor** (`0/8` on Ultra-Hard `U01–U08`, `CoT/100 = 41.7`).
- **Hard Grammar `minLength=8000` (`ArmC2`):** Ignored by Carbon (`2/8`, `140w`, `37.8/100`) and triggers runaway repetition crashes on Flash (`4/12` accuracy).
- **Multi-Round Forced Length (`ArmB2`, 4 rounds):** Recovers accuracy (`7/8`) by tapping hidden thinking (`th = 284..6,086`), but distorts the distribution into long-sentence padding (`SentW = 28.4`, `FDGPT = -2.77`, `PanZC = 0.445`, `EntZC = 0.347`, `CoT/100 = 48.4`).
- **Standard `"show your reasoning"` (`Carbon_LOW_Naive_Control`, `T=0.7`):** Solves math (`16/16`), but emits **polished LaTeX textbook prose** (`332.9` LaTeX tokens/doc, `PPL = 2.01`, `FDGPT = -3.32`, `W1_NLL = 1.185`, `PanZC = 0.216`, `Doubt/1k = 0.0`, `CoT/100 = 46.9`) — and **collapses to `1/3 (33.3%)`** on real MuJoCo physical manipulation.

---

## 3. Calibration Limit (Identifiability Ceiling)

On `review/known-reasoning-2026-12-16/` (`Qwen3-1.7B`, `n = 8` paired references), independent regenerations (`76.9%` token edit error) and 159-token prefix continuations (`75.7%` token edit error) remain statistically indistinguishable from the true original (`PanZC = 0.942 / 0.939` vs. `0.936`, `EntZC = 0.873 / 0.850` vs. `0.846`).

**Takeaway:** Distributional/Pangram tests provide **strong falsification** (proving Carbon's seeded loops and 4/5 Codex runs are not real CoT), while **causal fidelity** (knowing the visible reasoning actually drove the answer) is only guaranteed when hidden thinking is verified at **`thoughtsTokenCount = 0`** during forward generation — motivating the method in [`METHOD-AND-BENCHMARKS.md`](METHOD-AND-BENCHMARKS.md).
