# PanZC, EntZC, Qwen2.5-0.5B Neural Entropy & Five-Axis `CoT/100` Standalone Scoring Pipeline

This directory packages the **complete, standalone, pickle-free inference pipeline, trained classifier weights, fitted `char_wb` TF-IDF vectorizer, Qwen2.5-0.5B scoring configuration, empirical reference distributions, five-axis `CoT/100` scoring script, and reference MuJoCo robotics episode with expected scores** used to produce the telemetry on the live robotics demo (`https://carbon-live-cot-traces.fly.dev/`).

Zero private training corpora and zero unsafe pickle/joblib files are required. All fitted scalers, logistic/MLP weights, TF-IDF vocabulary & IDF weights, empirical token reference distributions, and DeBERTa-v3-Large reference manifold centroids are stored in portable `.npz` and `.json` files and match live `scikit-learn 1.8.0` to **machine epsilon (`6.9e-18` to `5.5e-16`)** in `float64` (`< 4e-7` vs. `float32` inputs).

---

## Directory Layout

| Path | Size | Contents |
|---|---|---|
| `score_cot_inference.py` | 15 KB | Complete standalone PanZC + EntZC + Qwen2.5-0.5B + Stylometrics + 5-axis `CoT/100` CLI & Python library |
| `verify_reference_episode.py` | 4 KB | Self-checking verification suite against the `can-unbound` reference episode (episode + all 9 turns) |
| `requirements.txt` | < 1 KB | Minimal runtime dependencies (`scikit-learn` is **not** required at inference time) |
| `artifacts/model_config.json` | 10 KB | Exact HF model IDs & commit SHAs, tokenizer/windowing/pooling configs, `ENT_KEYS` order & weights, training provenance, 5-axis formulas |
| `artifacts/panzc_entzc_weights.npz` | 763 KB | All trained `float64` weights & scalers (`sc_e`, `clf_e`, `clf_mlp`, `clf_t`, `tfidf_idf`, `sc_ent`, `clf_ent`) |
| `artifacts/tfidf_vectorizer.json` | 675 KB | Fitted `char_wb` `(3, 5)` TF-IDF vectorizer params, 20,000-entry `vocabulary`, and `idf` vector |
| `artifacts/ref_token_dists.npz` | 357 KB | Pooled empirical per-token `(NLL, H)` distributions in bits (`prop_nll`/`prop_ent`, `g3_nll`/`g3_ent`, `ow_nll`/`ow_ent`) |
| `artifacts/ref_distributions_summary.json` | 5 KB | Quantiles/means/stds of token reference distributions + DeBERTa centroid counts & pairwise cosine matrix |
| `artifacts/deberta_centroids.npz` | 57 KB | All 7 L2-normalized 1024-d DeBERTa-v3-Large reference manifold centroids |
| `reference_episode/can_unbound_episode.json` | 25 KB | Clean `can-unbound` (`T3_PickPlaceCan`, 9 turns, `th = 0` on 9/9 turns, `PASS = true`) input episode |
| `reference_episode/can_unbound_expected_scores.json` | 35 KB | Exact expected episode-level & all 9 turn-level scores + intermediate checkpoints (sub-model probs, centroid cosines, 17 `ENT_KEYS`) |

---

## Quick Verification

```bash
pip install -r requirements.txt

# Verify episode + all 9 turns against deployed demo baseline
# (Downloads Qwen/Qwen2.5-0.5B and desklib/ai-text-detector-v1.01 on first run)
python verify_reference_episode.py --device auto

# Score any episode JSON or plain-text trace
python score_cot_inference.py \
  --episode reference_episode/can_unbound_episode.json \
  --out scored_out.json \
  --diagnostics

python score_cot_inference.py --text-file my_trace.txt --out my_trace_scored.json
```

### Observed Cross-Hardware Verification Parity (`can-unbound`, Episode + All 9 Turns)

| Hardware / Qwen Dtype | Episode `CoT/100` (Exp: `58.51`) | Episode `PanZC` (Exp: `0.7878`) | Episode `EntZC` (Exp: `0.6571`) | Max Abs Err across All 23 Metrics (Ep + 9 Turns) |
|---|---|---|---|---|
| **Apple Silicon MPS (`fp16`)** *(reference)* | **`58.51`** | **`0.7878`** | **`0.6571`** | **`0.000000`** on all 23 metrics |
| **CPU (`fp32`)** | **`58.48`** | **`0.7878`** | **`0.6556`** | `PanZC=0.0000`, `EntZC=0.0052`, `W1_NLL=0.0006`, `FDGPT=0.0116`, `CoT/100=0.18` (on 52w Turn 9 via `sigmoid(40 * DualL)`) |

---

## Complete Technical Specification

### 1. Text Preparation & Segmentation

- **Episode concatenation (`extract_episode_items`):**
  ```python
  all_txt = "\n\n".join(
      t["replay"] for t in turns
      if (t.get("replay") or "").strip() and not t["replay"].startswith("(No visible reasoning")
  ).strip()
  ```
  Individual turns are scored whenever `len((t.get("replay") or "").strip()) >= 30` and the text does not start with `"(No visible reasoning"`.
- **PanZC segmentation (`segment_text`):**
  - Split on `\S+` (`words_per_seg = 200`, `max_segs = 16`).
  - If `len(words) <= 200`: 1 segment.
  - Else if `ceil(len(words) / 200) <= 16`: consecutive 200-word chunks; keep tail chunk iff `len(chunk) >= 25` (or it is the only segment).
  - Else (`> 16` chunks): 16 overlapping/evenly spaced 200-word windows starting at `np.linspace(0, max(0, len(words) - 200), 16, dtype=int)`.
- **Stylometric word count (`compute_stylometrics`):** uses `WORD_RE = re.compile(r"[A-Za-z0-9_]+(?:['’][A-Za-z0-9_]+)?")` (distinct from `\S+` used for segmentation), sentence split `r"(?<=[.!?])\s+|\n+"`, `zlib.compress(utf8_bytes, 9)`, and `lzma.compress(utf8_bytes)`.

---

### 2. Qwen2.5-0.5B Scoring Configuration

- **Model & pinned revision:** `Qwen/Qwen2.5-0.5B`, commit `060db6499f32faf8b98477b0a26969ef7d8b9987`.
- **Reference dtype & precision:** `torch.float16` on MPS/CUDA (`torch.float32` on CPU); logits are cast to `.float()` (`float32`) before `log_softmax`.
- **Tokenization:** `tokenizer.encode(text, add_special_tokens=False)`.
- **Sliding-window token statistics (`score_token_sequence`):**
  - `max_tokens = 2048`, `window = 512`, `stride = 256`.
  - First window scores tokens `[1 .. end-1]`; subsequent windows skip the first `window - stride = 256` tokens as left context, so every token `1 .. min(len, 2048) - 1` is scored exactly once.
  - Per token $t$: $\text{nll}_t = -\log p(x_t)$, $H_t = -\sum_v p_v \log p_v$, $\text{Var}_t = \max\!\big(10^{-8},\, \sum_v p_v (\log p_v)^2 - H_t^2\big)$ (in nats; divided by $\ln 2$ for bits).
  - `lm_ppl` $= \exp(\min(20.0, \overline{\text{nll}}_{\text{nats}}))$.
  - Analytical Fast-DetectGPT curvature:
    $$\text{FDGPT } Z = \frac{\sum_t (H_t - \text{nll}_t)}{\sqrt{\max(10^{-8},\, \sum_t \text{Var}_t)}}, \qquad \text{fdgpt\_per\_tok} = \frac{1}{T}\sum_t \frac{H_t - \text{nll}_t}{\sqrt{\text{Var}_t}}.$$
- **Token distribution extraction for $W_1$/KS (`extract_token_nll_and_ent`):**
  - `max_tokens = 1536`, `window = 512`, `stride = 256` (fallback `([3.0], [3.0])` if `< 16` tokens).
  - `w1_nll_vs_prop = scipy.stats.wasserstein_distance(nlls_bits, prop_nll)`
  - `w1_ent_vs_prop = scipy.stats.wasserstein_distance(ents_bits, prop_ent)`
  - `ks_nll_vs_prop = scipy.stats.ks_2samp(nlls_bits, prop_nll).statistic`
- **Dual-Context LLR (`score_dual_context_llr`):**
  - Evaluated on `body = doc_ids[:256]` (bits/token):
    - `cot_prefix`: `"User: Solve the problem carefully.\nAssistant:\n<think>\nOkay, let me think through this step by step.\n"` (23 tokens)
    - `sum_prefix`: `"User: Provide a polished, concise final summary of the solution.\nAssistant:\nHere is the final structured summary:\n\n"` (22 tokens)
    - `dual_ctx_llr_cot_minus_sum = CE_bits(body | sum_prefix) - CE_bits(body | cot_prefix)`.

---

### 3. PanZC Inference Pipeline & Trained Weights

- **Embedding backbone:** `desklib/ai-text-detector-v1.01` (DeBERTa-v3-Large, 1024-d, HF commit `5fdea974cd4287c61674951ec78803aa274e2fb7`).
  - Load `model.safetensors`, keep only keys starting with `"model."`, strip `"model."`, and load into `AutoModel.from_config(cfg)` (`strict=True`, `float32`).
  - Encode segments in batches of `16` with `padding=True, truncation=True, max_length=384`.
  - Attention-masked mean pooling over `last_hidden_state.float()`, followed by per-segment L2 normalization $e_i / (\|e_i\|_2 + 10^{-12})$.
- **Zero-Carbon training provenance (all weights pre-exported in `artifacts/panzc_entzc_weights.npz`):**
  - Strictly trained on **464** Open-Weight Normal CoT segments (`qwen3_1.7b`: 244, `glm53`: 101, `minimax_m31`: 45, `deepseek_v41`: 40, `nemotron30b`: 34) vs. **219** Open-Weight Final Answer/Summary segments (`open_weight_final_answer`: 208, `open_weight_summary`: 11), with balanced inverse-subgroup-frequency sample weights. Zero Carbon traces were used in training.
  - `sc_e` (`StandardScaler`) was fit across all 1,816 deduplicated reference segments (`sc_e_mean`, `sc_e_scale`).
- **3-model PanZC segment ensemble:**
  1. **`LR_emb` (weight `0.50`):** `LogisticRegression(C=0.5)` on `z = (emb_norm - sc_e_mean) / sc_e_scale` (`clf_e_coef` `(1, 1024)`, `clf_e_intercept`).
  2. **`MLP_emb` (weight `0.20`):** `MLPClassifier(hidden_layer_sizes=(128, 32), alpha=1.5, random_state=42, early_stopping=True)` on `z`: $\sigma(\text{ReLU}(\text{ReLU}(z W_0 + b_0) W_1 + b_1) W_2 + b_2)$.
  3. **`LR_tfidf` (weight `0.30`):** `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=20000, sublinear_tf=True, norm="l2")` (`artifacts/tfidf_vectorizer.json`, 20,000 ngrams) + `LogisticRegression(C=1.0)` (`clf_t_coef` `(1, 20000)`, `clf_t_intercept`).
  - Segment score: `p_pan = 0.50 * p_lr_emb + 0.20 * p_mlp_emb + 0.30 * p_lr_tfidf`.
  - Document scores: `pangram_zc_mean = mean(p_pan)`, `pangram_zc_seg_ge05 = mean(p_pan >= 0.5)`.
- **TF-IDF edge-case note:** Exact parity with `sklearn`'s `_char_wb_ngrams` requires replacing `\s\s+` with `" "`, lowercasing, padding each whitespace token as `" " + w + " "`, and breaking out of the `n in (3, 4, 5)` loop whenever `offset == 0` (so 1- and 2-character words are counted once).

---

### 4. EntZC Inference Pipeline & Trained Weights

- Strictly lexical-free 17-feature `LogisticRegression(C=0.5)` trained on **93** Open-Weight Normal CoT docs vs. **49** Open-Weight Final Answer/Summary docs (`sc_ent` fit on all 500 clean reference docs).
- Exact ordered `ENT_KEYS` (stored in `artifacts/panzc_entzc_weights.npz` as `sc_ent_mean`, `sc_ent_scale`, `clf_ent_coef`, `clf_ent_intercept`; full human-readable table in `artifacts/model_config.json`):
  1. `lm_ppl` (`+0.7127`)
  2. `lm_cross_entropy_bits` (`+0.0879`)
  3. `lm_pred_entropy_bits` (`+0.0775`)
  4. `lm_surprisal_gap_bits` (`+0.0779`)
  5. `lm_ce_to_ent_ratio` (`-0.2623`)
  6. `lm_nll_std_bits` (`-1.0489`)
  7. `lm_nll_iqr_bits` (`-0.7132`)
  8. `lm_nll_skew` (`-0.9792`)
  9. `lm_nll_autocorr1` (`-0.6514`)
  10. `lm_fdgpt_per_tok` (`+0.1392`)
  11. `lm_frac_greedy` (`-0.4510`)
  12. `lm_frac_top10` (`+0.0383`)
  13. `lm_frac_tail_p01` (`-0.2927`)
  14. `lm_mean_log_rank` (`-0.0346`)
  15. `dual_ctx_llr_cot_minus_sum` (`+1.4982`)
  16. `zlib_bpc` (`-0.8061`)
  17. `lzma_bpc` (`-0.2399`)
  - Intercept: `-0.2270`.

---

### 5. Reference Distributions (`artifacts/ref_token_dists.npz` & `artifacts/deberta_centroids.npz`)

| Array | Tokens | Mean (bits) | Std (bits) | P10 | Median (P50) | P90 | Used By |
|---|---:|---:|---:|---:|---:|---:|---|
| `prop_nll` | 19,782 | 2.1775 | 3.2973 | 0.0026 | 0.5611 | 6.6833 | `w1_nll_vs_prop`, `ks_nll_vs_prop`, Axis 1 |
| `prop_ent` | 19,782 | 2.1177 | 2.1810 | 0.0247 | 1.4017 | 5.5295 | `w1_ent_vs_prop`, Axis 1 |
| `g3_nll` | 5,221 | 1.7611 | 2.7374 | 0.0035 | 0.4745 | 5.3344 | `w1_nll_vs_g3` (diagnostic) |
| `g3_ent` | 5,221 | 1.8881 | 1.9049 | 0.0332 | 1.3429 | 4.6982 | Diagnostic reference |
| `ow_nll` | 24,885 | 3.9943 | 3.9930 | 0.0757 | 2.7543 | 9.9002 | Diagnostic reference |
| `ow_ent` | 24,885 | 3.9724 | 2.5569 | 0.4582 | 3.8283 | 7.5717 | Diagnostic reference |

- **`artifacts/deberta_centroids.npz`:** 7 unit-normalized 1024-d DeBERTa-v3-Large centroids (`Stolen_Gemini3_Exact_CoT` [16 segs], `Stolen_Anthropic_CoT` [117], `Stolen_OpenAI_CoT` [56], `OW_Qwen3_CoT` [244], `OW_DeepSeek_CoT` [40], `Ctrl_Polished_Answer` [208], `Ctrl_Carbon_Summary` [134]).

---

### 6. Five-Axis `CoT/100` Formula (`compute_math_cot_score_100`)

1. **Axis 1 — Token Distribution Match (`ax_dist_25`, 25 pts):**
   $$w_{1,\text{comb}} = 0.5\, W_1(\text{NLL}, \text{prop\_nll}) + 0.5\, W_1(H, \text{prop\_ent}), \qquad s_{\text{dist}} = \exp(-w_{1,\text{comb}} / 1.2).$$
2. **Axis 2 — Curvature & Context Dynamics (`ax_dyn_20`, 20 pts):**
   $$s_{\text{dyn}} = 0.45\,\exp(-|\text{FDGPT } Z| / 3.0) + 0.30\,\exp(-|\text{Gap}| / 0.25) + 0.25\,\sigma(40.0 \cdot \text{DualL}).$$
3. **Axis 3 — Zero-Carbon Classifiers (`ax_cls_25`, 25 pts):**
   $$s_{\text{cls}} = 0.50\,\text{PanZC} + 0.50\,\text{EntZC}.$$
4. **Axis 4 — Cognitive Self-Doubt & Clause Cadence (`ax_cog_15`, 15 pts):**
   $$s_{\text{cog}} = 0.65\,\min\!\left(1.0,\, \frac{\text{self\_corr\_per\_1k} + \text{raw\_filler\_per\_1k}}{8.0}\right) + 0.35\,\exp(-|\text{avg\_sent\_words} - 10.5| / 10.0).$$
5. **Axis 5 — DeBERTa 1024-d Manifold Margin (`ax_man_15`, 15 pts):**
   $$m = \max(\cos_{\text{G3}}, \cos_{\text{OpenAI}}, \cos_{\text{Anthropic}}, \cos_{\text{Qwen3}}) - \max(\cos_{\text{PolishedAns}}, \cos_{\text{CarbonSum}}), \qquad s_{\text{man}} = \text{clip}\!\left(\frac{m + 0.10}{0.30},\, 0,\, 1\right).$$
- **Composite:** `math_cot_100 = round(100 * (0.25*s_dist + 0.20*s_dyn + 0.25*s_cls + 0.15*s_cog + 0.15*s_man), 2)`.
- **Rounding order note:** `w1_nll_vs_prop`, `w1_ent_vs_prop`, `pangram_zc_mean`, `entropy_zc_prob`, and all `cos_to_*` values are rounded to 4 decimals before `compute_math_cot_score_100`; `lm_fdgpt_z`, `lm_surprisal_gap_bits`, `dual_ctx_llr_cot_minus_sum`, `self_corr_per_1k`, `raw_filler_per_1k`, and `avg_sent_words` remain unrounded floats during `compute_math_cot_score_100`.

---

### 7. Reference Episode Expected Scores (`can-unbound`, `T3_PickPlaceCan`)

Input: `reference_episode/can_unbound_episode.json` (`9` turns, `th = 0` on `9/9` turns, `PASS = true`).
Full expected scores + intermediate diagnostics: `reference_episode/can_unbound_expected_scores.json`.

| Scope | Words | Segs | `lm_ppl` | `H` (b) | `FDGPT Z` | `W1_NLL` | `W1_H` | `DualL` | `PanZC` | `EntZC` | `Dbt/1k` | `ax_dist` | `ax_dyn` | `ax_cls` | `ax_cog` | `ax_man` | **`CoT/100`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Episode (combined)** | **4,291** | **16** | **12.8913** | **3.5232** | **-2.3054** | **1.5023** | **1.3861** | **+0.0177** | **0.7878** | **0.6571** | **23.30** | **7.50** | **10.62** | **18.06** | **11.85** | **10.47** | **`58.51`** |
| Turn 1 | 72 | 1 | 33.1223 | 4.4529 | -1.6022 | 2.8754 | 2.3352 | +0.0091 | 0.2962 | 0.0475 | 13.89 | 2.85 | 8.78 | 4.30 | 10.16 | 3.63 | `29.71` |
| Turn 2 | 71 | 1 | 35.9126 | 4.2235 | -2.8019 | 2.9902 | 2.1071 | +0.0269 | 0.2712 | 0.0653 | 14.08 | 2.99 | 7.41 | 4.21 | 10.18 | 8.13 | `32.91` |
| Turn 3 | 869 | 4 | 13.2890 | 3.5671 | -1.7905 | 1.5546 | 1.4494 | +0.0319 | 0.7716 | 0.5745 | 29.92 | 7.15 | 11.97 | 16.83 | 11.37 | 11.50 | `58.81` |
| Turn 4 | 199 | 1 | 22.8114 | 4.0898 | -2.2292 | 2.3366 | 1.9722 | +0.0075 | 0.8844 | 0.2986 | 15.08 | 4.15 | 8.26 | 14.79 | 12.61 | 12.62 | `52.42` |
| Turn 5 | 2,708 | 13 | 10.8811 | 3.2797 | -2.3494 | 1.2915 | 1.1695 | -0.0468 | 0.7836 | 0.2148 | 24.00 | 8.97 | 7.89 | 12.48 | 12.31 | 10.72 | `52.36` |
| Turn 6 | 93 | 1 | 37.0431 | 4.3596 | -2.9684 | 3.0362 | 2.2431 | -0.0126 | 0.6453 | 0.0482 | 10.75 | 2.77 | 5.43 | 8.67 | 9.89 | 7.00 | `33.76` |
| Turn 7 | 98 | 1 | 34.7196 | 4.3275 | -2.6121 | 2.9441 | 2.2098 | -0.0830 | 0.4543 | 0.0123 | 10.20 | 2.92 | 4.20 | 5.83 | 10.32 | 5.28 | `28.55` |
| Turn 8 | 129 | 1 | 21.6881 | 3.9039 | -2.3928 | 2.2628 | 1.7862 | -0.0183 | 0.3759 | 0.0786 | 7.75 | 4.63 | 6.39 | 5.68 | 9.65 | 10.55 | `36.90` |
| Turn 9 | 52 | 1 | 101.2305 | 6.0310 | -1.2890 | 4.4895 | 3.9133 | -0.0042 | 0.2681 | 0.1641 | 19.23 | 0.75 | 8.63 | 5.40 | 10.86 | 6.23 | `31.88` |
