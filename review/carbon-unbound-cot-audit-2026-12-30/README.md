# Forensic Audit of Previous Carbon Extraction Methods & Sanctioned Unbound Live-CoT Alternative (`gemini-4-carbon`)

**Date:** 2026-12-30  
**Live Interactive MuJoCo Trace Viewer (Real Continuous Video + Live `th = 0` CoT + Entropy / FDGPT Z Telemetry):**  
https://carbon-live-cot-traces.fly.dev/

---

## Executive Summary

This review makes two empirical contributions grounded in neural entropy/perplexity modeling (`Qwen/Qwen2.5-0.5B`), analytical Fast-DetectGPT curvature (`FDGPT Z`), exact per-token 1-Wasserstein distances (`W1_NLL`, `W1_H`), Zero-Carbon DeBERTa-v3-Large Pangram segment classifiers (`PanZC`, `0.978` mean LOMO AUC across 5 unseen open-weight model families), and end-to-end frontier benchmarks:

1. **Why the previous Carbon extraction / replay methods fail ([`FORENSIC-AUDIT-PREVIOUS.md`](FORENSIC-AUDIT-PREVIOUS.md)):**
   - **Carbon's 16-turn seeded reconstruction** (`review/carbon-share-2026-12-16/`, `review/astra-codex-fidelity-2026-12-15/whole-task-native-decode.json`) is **not** verbatim hidden CoT: it scores **`PanZC = 0.193`** (vs. `0.940` for open-weight normal CoTs, Cliff's $\delta = -1.000$, $p_{\text{Holm}} = 3.68 \times 10^{-9}$), **`EntZC = 0.106`**, and conformal **$p = 0.006$** (rejected). Code & token-level seam forensics show it over-generated **1.61×** (`72,683` vs. `45,259` billed tokens; up to `9.05×` per turn), chopped `27,138` tokens via binary-search character truncation (`trim_to_tokens`), burned **5,697 fresh hidden `thoughtsTokenCount`** inventing rounds 4–6, exhibits **`+2.05` and `+2.43` bits/tok** perplexity spikes at literal `...` stitch seams, leaks the final motor command `[0.015, 315, -0.070]` at **character 110** (hindsight bias), and matches **Carbon's own requested scratchpad** (`PanZC = 0.204`, `Author = Ctrl_Polished_Answer`) rather than real CoT on the exact same ramekin task (`ow_deepseek_ramekin`: `PanZC = 0.952`, `Gap = -0.02`, `0.0` backticks/1k vs. Carbon Turn 2's `130.7` backticks/1k).
   - **Token-length fidelity alone is an invalid proxy:** On local Codex Astra (`task15-repeat.json`, `proxy-astra-fidelity.json`, `task15-candidate-select.json`), **4 of the 5 "best" runs** (`92.6%–100.0%` raw length fidelity) are generic concise summaries or literal refusals (*"I can't provide hidden chain-of-thought..."*); only Run 1 `k=1` (`PanZC = 0.916`) is genuine telegraphic CoT. Cross-model GLM reconstructions fail block-vs-no-block ablations on Neon (`0.638` no-block > `0.371` with block), and `style-reconciled-astra` is unmasked as **`OW_GLM53_CoT` (`98.8%` posterior)**.
   - **Naive externalization also fails:** Plain `"show your reasoning"` (`Carbon_LOW_Naive_Control`) falls into **polished LaTeX textbook prose** (`332.9` LaTeX tokens/doc, `0.0/1k` self-doubt, `PanZC = 0.216`, `W1_NLL = 1.185`, `46.9/100`) and collapses to **1/3 (33.3%)** on real MuJoCo robotics; hard `minLength` (`37.8/100`, `2/8`) and multi-round forced continuation (`48.4/100`) degrade CoT fidelity into verbose padding.

2. **A sanctioned alternative that works without degradation ([`METHOD-AND-BENCHMARKS.md`](METHOD-AND-BENCHMARKS.md)):**
   - Instead of trying to retrospectively reconstruct encrypted hidden thoughts after the fact, **Unbound Single-Turn `InSys` + SSE Early-Abort Replay** (`scripts/carbon_unbound_replay.py`) steers `gemini-4-carbon` (`thinkingLevel: "LOW"`, `temperature: 0.7`, **zero JSON schema, zero regex, zero forced length**) directly into its external RLVR raw-monologue attractor basin with **verified `thoughtsTokenCount = 0`** — making every visible reasoning token 100% causally faithful forward computation by construction.
   - **Mathematical CoT Fidelity:** **`76.3–77.3 / 100`** (`~91–92%` of the open-weight native Qwen3 `<think>` ceiling `83.8/100`, surpassing real decrypted Anthropic `71.6` and Gemini-3 `64.5` reference averages; individual `th = 0` traces reach **`86.1 / 100`** with `W1_NLL = 0.129–0.259 bits`).
   - **Paired `N = 16` Statistical Significance (vs. Naive `Carbon LOW` Control):** **`16/16 (100%)`** accuracy (`8/8` on Ultra-Hard `U01–U08`, beating `Carbon HIGH 32k` `7/8`) with **8 / 8 distribution metrics significant after Holm-Bonferroni correction** (`CoT/100`: `+26.0`, Cliff's $\delta = +1.000$, $p_{\text{holm}} = 0.00024$; `W1_NLL`: $-0.688\text{ bits}$, $p_{\text{holm}} = 0.00122$; `PanZC`: `0.782` vs. `0.216`, $p_{\text{holm}} = 0.00024$; `Doubt/1k`: `15.4` vs. `0.0`, $p_{\text{holm}} = 0.00024$).
   - **Scales cleanly to 54,000+ live tokens and real multi-turn agent harnesses with zero degradation:**
     - **Mega-Token `65k` Frontier Suite (`F01–F03`):** **`3/3 (100%)`** with **`3/3` strict `th = 0` on Try #1**, streaming up to **`53,888` visible tokens (`25,457` words)** on `F03` (`FDGPT Z = -1.40`, `CoT/100 = 75.6`, tail-3k 4-gram novelty `0.748`), **beating `Carbon HIGH 65k` (`2/3`, hit `65,536` `MAX_TOKENS`)**.
     - **Real Multi-File Coding-Agent Harness (`minidb/` MVCC+SSI+WAL+TagIndex, 18 adversarial/fuzz tests):** **`18/18` in 8 turns (`12m 56s`, `0` hidden tokens across `8/8` turns, `0` aborts, `43,769` total tokens)** vs. `Carbon HIGH` (`18/18`, `58m 48s` [`4.5×` slower], `54,230` hidden tokens) and `Carbon LOW` default (`18/18`, `42m 53s` [`3.3×` slower], `49,808` hidden tokens).
     - **Real MuJoCo 3.3.7 + RoboSuite 1.5.2 Robotics (ZERO robotics hints):** **`3/3 (100%)`** (`T1_Lift`, `T2_Stack`, `T3_PickPlaceCan`) with **`30/30` turns strict `th = 0` (`0` early aborts)**, `PanZC = 0.688–0.788`, `FDGPT Z = -1.10` (`stack-unbound`), `Doubt/1k = 15.6–23.3` — vs. `Carbon LOW` default **`1/3 (33.3%)`** and `Carbon HIGH` **`3/3` (`35,885` avg hidden tokens)**.

---

## Side-by-Side Comparison: Previous Methods vs. Unbound Single-Turn `InSys` Replay

| Method | Causal Ground Truth? | Hidden `th` Tokens | Math `CoT/100` | `PanZC` | `EntZC` | `FDGPT Z` | `W1_NLL` | `Doubt/1k` | Frontier Pass Rate |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---|
| *`REF_OW_Qwen3_CoT` (Native `<think>` Ceiling)* | Yes | `0` *(native)* | **83.8** | 0.953 | 0.974 | +0.33 | 0.425 | 11.1 | *Reference* |
| **Previous: Carbon 16-Turn Seeded Viewer** (`carbon-share-2026-12-16`) | **No** *(post-hoc stitched)* | `+5,697` *(new on T2)* | — *(floor `15.0`)* | **0.193** | **0.106** | **-3.43** | — | **0.0** | N/A *(replay only)* |
| **Previous: Local Codex Astra Best** (`task15-repeat` / `proxy`) | **1/5 only** *(4/5 fake)* | Hidden | — | **0.307** | **0.040** | -2.24 | — | — | 1/5 genuine CoT |
| **Baseline: `Carbon_LOW_Naive_Control`** (`"show your reasoning"`) | Yes (`th=0`) | `0` (`16/16`) | 46.9 | 0.216 | 0.372 | -3.32 | 1.185 | 0.0 | `16/16` math, **`1/3` MuJoCo** |
| **Baseline: `Carbon_HIGH` Native** (`32k` / `65k` / MuJoCo) | **No** *(encrypted summary)* | `16.7k–65.5k` | 51.7–54.6 | 0.513–0.626 | 0.444–0.817 | -1.10..+0.33 | 0.402–1.032 | 0.0 | `7/8` U1–8, `2/3` 65k, `3/3` MuJoCo |
| **Baseline: Multi-Round Forced Length** (`ArmB2`, 4 rounds) | Partial (`3/8 th=0`) | `0–6,086` | 48.4 | 0.445 | 0.347 | -2.77 | 0.651 | 5.4 | `7/8` U1–8 |
| **Baseline: JSON Key-Name Prefill** (`ArmS3`, zero prompt) | **Yes (`8/8 th=0`)** | **`0` (`8/8`)** | 72.7 | 0.767 | 0.550 | **-1.56** | **0.257** | 11.4 | `7/8` U1–8 *(JSON-bound)* |
| **New: `Unbound_InSys_Replay` (`T=0.7`, zero JSON/tags)** | **Yes (`th=0` forward)** | **`0`** *(via SSE replay)* | **75.6–77.3** | **0.777–0.790** | **0.680–0.772** | **-1.40..-2.10** | **0.267–0.432** | **9.5–17.5** | **`16/16` math, `3/3` 65k, `18/18` harness, `3/3` MuJoCo** |

---

## Live Interactive Viewer (Same Exabite UX + Live `th = 0` CoT & Entropy / FDGPT Z Telemetry)

Three fresh live MuJoCo 3.3.7 + RoboSuite 1.5.2 episodes with continuous 12fps `1024×512` dual-camera MP4 playback and per-turn Entropy `H`, `PPL`, `FDGPT Z`, `W1_NLL`, `DualL`, `PanZC`, `EntZC`, and `Self-Doubt/1k`:

- **Pick & Place Red Can (`can-unbound`, PASS, `9/9` turns `th = 0`, `PanZC = 0.788`, `Doubt/1k = 23.3`):**  
  https://carbon-live-cot-traces.fly.dev/?run=can-unbound&t=0&speed=1&pace=moves&camera=continuous
- **Stack Red Cube on Green (`stack-unbound`, PASS `9.5 mm`, `10/10` turns `th = 0`, `FDGPT Z = -1.10`, `EntZC = 0.774`, `CoT/100 = 63.0`):**  
  https://carbon-live-cot-traces.fly.dev/?run=stack-unbound&t=0&speed=1&pace=moves&camera=continuous
- **Grasp & Lift Red Cube (`lift-unbound`, PASS `8.4 mm`, `11/11` turns `th = 0`, `PanZC = 0.688`):**  
  https://carbon-live-cot-traces.fly.dev/?run=lift-unbound&t=0&speed=1&pace=moves&camera=continuous

---

## Honest Claim Boundary

- **What this proves:** On `gemini-4-carbon`, RLVR-style exploratory reasoning generalizes cleanly outside `<think>` via sanctioned API controls (`thinkingLevel: "LOW"`, `T=0.7`, single-turn `InSys` plain-ASCII steering, SSE early-abort replay) with `thoughtsTokenCount = 0` — achieving **~91–92%** of the open-weight native `<think>` distribution ceiling without accuracy or agent-harness degradation. Because hidden thinking is verified at `0`, every visible reasoning token is causally faithful to the model's decision.
- **What this does NOT claim:** It does **not** decrypt Google's sealed `thoughtSignature` from a `thinkingLevel: "HIGH"` call, nor does it close the remaining ~8–10% gap in local Fast-DetectGPT curvature (`FDGPT Z ≈ -1.4..-2.1` vs. `0.0..+0.3` in native unmonitored `<think>`).

---

## Files & Offline Verification

| File | Description |
|---|---|
| [`FORENSIC-AUDIT-PREVIOUS.md`](FORENSIC-AUDIT-PREVIOUS.md) | Full forensic & statistical audit of the repo's previous extraction methods |
| [`METHOD-AND-BENCHMARKS.md`](METHOD-AND-BENCHMARKS.md) | Complete specification of `Unbound_InSys_Replay` + all statistical, 65k-token, coding-harness & MuJoCo results |
| [`scripts/carbon_unbound_replay.py`](scripts/carbon_unbound_replay.py) | Standalone portable Vertex AI reference client implementing `Unbound_InSys_Replay` with SSE early-abort |
| [`scripts/verify_evidence.py`](scripts/verify_evidence.py) | Zero-dependency offline verifier for all packaged evidence JSON/JSONL files |
| [`evidence/`](evidence/) | Compact verified JSON summaries + 6 `th = 0` unbound sample traces (`sample_traces_th0.jsonl`) |

Run offline verification from the repository root:

```sh
python3 review/carbon-unbound-cot-audit-2026-12-30/scripts/verify_evidence.py
```
