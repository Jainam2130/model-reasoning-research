#!/usr/bin/env python3
"""Standalone, pickle-free inference pipeline for:
  1. Qwen/Qwen2.5-0.5B token-level neural entropy, perplexity, analytical
     Fast-DetectGPT curvature Z, dual-context LLR, and W1/KS distances against
     pooled empirical proprietary CoT token distributions.
  2. PanZC (Zero-Carbon DeBERTa-v3-Large + char_wb 3-5 TF-IDF 3-model ensemble)
     and 1024-d DeBERTa reference manifold centroid cosines.
  3. EntZC (Zero-Carbon 17-feature pure-entropy logistic classifier).
  4. Stylometrics (self-correction, raw fillers, avg sentence words, compression).
  5. Five-axis 0-100 Mathematical CoT Closeness Score (CoT/100) used on the live
     MuJoCo robotics demo (https://carbon-live-cot-traces.fly.dev/).

Zero private corpus files and zero pickle/.joblib files required: all fitted
scalers, classifier weights, TF-IDF vocabulary/IDF, reference token
distributions, and DeBERTa centroids are loaded from ./artifacts/.

Usage:
  python score_cot_inference.py --episode reference_episode/can_unbound_episode.json --out scored.json --diagnostics
  python score_cot_inference.py --text-file trace.txt --out trace_scored.json
"""
from __future__ import annotations

import argparse
import json
import lzma
import math
import re
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from scipy import stats
from scipy.sparse import csr_matrix
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

# ---------------------------------------------------------------------------
# Exact regex definitions (identical to score_neural_entropy.py & score_cot_distribution_math.py)
# ---------------------------------------------------------------------------
SEG_WORD_RE = re.compile(r"\S+")
WS_RE = re.compile(r"\s\s+")
WORD_RE = re.compile(r"[A-Za-z0-9_]+(?:['’][A-Za-z0-9_]+)?")

RE_SELF_CORR = re.compile(
    r"\b(?:wait|actually|hmm|hold on|on second thought|unless|recheck|reconsider|"
    r"oh|oops|nope|no wait|scratch that|wait a second|wait a minute|mistake|wrong)\b",
    re.I,
)
RE_RAW_FILLER = re.compile(
    r"\b(?:okay|ok|alright|let's see|so,|right,|well,|huh|hmm|uh|wait|ah,|aha)\b",
    re.I,
)

COT_PREFIX_STR = (
    "User: Solve the problem carefully.\nAssistant:\n<think>\n"
    "Okay, let me think through this step by step.\n"
)
SUM_PREFIX_STR = (
    "User: Provide a polished, concise final summary of the solution.\n"
    "Assistant:\nHere is the final structured summary:\n\n"
)

ENT_KEYS = [
    "lm_ppl", "lm_cross_entropy_bits", "lm_pred_entropy_bits",
    "lm_surprisal_gap_bits", "lm_ce_to_ent_ratio", "lm_nll_std_bits",
    "lm_nll_iqr_bits", "lm_nll_skew", "lm_nll_autocorr1",
    "lm_fdgpt_per_tok", "lm_frac_greedy", "lm_frac_top10",
    "lm_frac_tail_p01", "lm_mean_log_rank", "dual_ctx_llr_cot_minus_sum",
    "zlib_bpc", "lzma_bpc",
]

KEEP_KEYS = [
    "words", "math_cot_100", "lm_ppl", "lm_pred_entropy_bits", "lm_cross_entropy_bits",
    "lm_surprisal_gap_bits", "lm_fdgpt_z", "dual_ctx_llr_cot_minus_sum",
    "w1_nll_vs_prop", "w1_ent_vs_prop", "ks_nll_vs_prop",
    "pangram_zc_mean", "pangram_zc_seg_ge05", "entropy_zc_prob",
    "self_corr_per_1k", "raw_filler_per_1k", "doubt_per_1k", "avg_sent_words",
    "ax_dist_25", "ax_dyn_20", "ax_cls_25", "ax_cog_15", "ax_man_15",
]


# ---------------------------------------------------------------------------
# Segmentation & Stylometrics
# ---------------------------------------------------------------------------
def segment_text(text: str, words_per_seg: int = 200, max_segs: int = 16) -> list[str]:
    """Whitespace-delimited 200-word segmentation matching training & demo scoring."""
    words = SEG_WORD_RE.findall(text or "")
    if not words:
        return []
    if len(words) <= words_per_seg:
        return [" ".join(words)]
    segs = []
    tc = math.ceil(len(words) / words_per_seg)
    if tc <= max_segs:
        for i in range(0, len(words), words_per_seg):
            c = words[i : i + words_per_seg]
            if len(c) >= 25 or not segs:
                segs.append(" ".join(c))
    else:
        for idx in np.linspace(0, max(0, len(words) - words_per_seg), max_segs, dtype=int):
            segs.append(" ".join(words[idx : idx + words_per_seg]))
    return segs


def compute_stylometrics(text: str) -> dict[str, float]:
    """Exact stylometric & compression subset required for EntZC and Axis 4."""
    w = [x.lower() for x in WORD_RE.findall(text)]
    nw = max(1, len(w))
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if WORD_RE.search(s)]
    sent_lens = [len(WORD_RE.findall(s)) for s in sents] or [0]
    mean_sl = float(np.mean(sent_lens))

    b = text.encode("utf-8")
    zlib_bpc = 8.0 * len(zlib.compress(b, 9)) / max(1, len(b))
    lzma_bpc = 8.0 * len(lzma.compress(b)) / max(1, len(b))

    return {
        "words": len(w),
        "zlib_bpc": zlib_bpc,
        "lzma_bpc": lzma_bpc,
        "avg_sent_words": mean_sl,
        "self_corr_per_1k": 1000.0 * len(RE_SELF_CORR.findall(text)) / nw,
        "raw_filler_per_1k": 1000.0 * len(RE_RAW_FILLER.findall(text)) / nw,
    }


# ---------------------------------------------------------------------------
# Qwen/Qwen2.5-0.5B Neural Entropy, Fast-DetectGPT Z, Dual-Context LLR, W1/KS
# ---------------------------------------------------------------------------
@torch.no_grad()
def score_token_sequence(
    model,
    input_ids: list[int],
    device: str,
    max_tokens: int = 2048,
    window: int = 512,
    stride: int = 256,
) -> dict[str, Any]:
    """Sliding-window exact per-token NLL, Shannon entropy, and analytical Fast-DetectGPT Z."""
    ids = input_ids[:max_tokens]
    if len(ids) < 8:
        return {}

    nlls_nats, ent_nats, var_nats = [], [], []
    greedy_hits, top10_hits, tail_hits, log_ranks = [], [], [], []
    LN2 = math.log(2.0)

    pos = 0
    while pos < len(ids):
        end = min(len(ids), pos + window)
        score_start = 1 if pos == 0 else (window - stride)
        chunk = ids[pos:end]
        if len(chunk) <= score_start:
            break

        inp = torch.tensor([chunk], dtype=torch.long, device=device)
        logits = model(inp).logits[0, :-1, :].float()
        targets = inp[0, 1:]

        s_idx = score_start - 1
        logits = logits[s_idx:]
        targets = targets[s_idx:]

        log_probs = torch.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)

        tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        tok_nll = -tok_lp

        mu = (probs * log_probs).sum(dim=-1)
        ent = -mu
        ex2 = (probs * (log_probs * log_probs)).sum(dim=-1)
        var = torch.clamp(ex2 - mu * mu, min=1e-8)

        argmax_ids = logits.argmax(dim=-1)
        is_greedy = (argmax_ids == targets).float()
        target_logits = logits.gather(-1, targets.unsqueeze(-1))
        ranks = (logits > target_logits).sum(dim=-1).float()
        is_top10 = (ranks < 10).float()
        is_tail = (torch.exp(tok_lp) < 0.01).float()
        lrank = torch.log2(ranks + 1.0)

        nlls_nats.append(tok_nll.cpu().numpy())
        ent_nats.append(ent.cpu().numpy())
        var_nats.append(var.cpu().numpy())
        greedy_hits.append(is_greedy.cpu().numpy())
        top10_hits.append(is_top10.cpu().numpy())
        tail_hits.append(is_tail.cpu().numpy())
        log_ranks.append(lrank.cpu().numpy())

        if end == len(ids):
            break
        pos += stride

    all_nll = np.concatenate(nlls_nats)
    all_ent = np.concatenate(ent_nats)
    all_var = np.concatenate(var_nats)
    all_greedy = np.concatenate(greedy_hits)
    all_top10 = np.concatenate(top10_hits)
    all_tail = np.concatenate(tail_hits)
    all_lrank = np.concatenate(log_ranks)

    all_nll_bits = all_nll / LN2
    all_ent_bits = all_ent / LN2

    mean_nll_nats = float(np.mean(all_nll))
    mean_nll_bits = float(np.mean(all_nll_bits))
    mean_ent_bits = float(np.mean(all_ent_bits))

    fdgpt_z = float(np.sum(all_ent - all_nll) / math.sqrt(max(1e-8, float(np.sum(all_var)))))
    fdgpt_per_tok = float(np.mean((all_ent - all_nll) / np.sqrt(all_var)))

    if len(all_nll_bits) > 4 and np.std(all_nll_bits) > 1e-8:
        ac1 = float(np.corrcoef(all_nll_bits[:-1], all_nll_bits[1:])[0, 1])
    else:
        ac1 = 0.0

    return {
        "n_scored_tokens": int(len(all_nll)),
        "lm_ppl": float(math.exp(min(20.0, mean_nll_nats))),
        "lm_cross_entropy_bits": mean_nll_bits,
        "lm_pred_entropy_bits": mean_ent_bits,
        "lm_surprisal_gap_bits": mean_nll_bits - mean_ent_bits,
        "lm_ce_to_ent_ratio": mean_nll_bits / max(1e-6, mean_ent_bits),
        "lm_nll_std_bits": float(np.std(all_nll_bits)),
        "lm_nll_iqr_bits": float(np.percentile(all_nll_bits, 75) - np.percentile(all_nll_bits, 25)),
        "lm_nll_skew": float(stats.skew(all_nll_bits)) if len(all_nll_bits) > 5 else 0.0,
        "lm_nll_autocorr1": ac1,
        "lm_fdgpt_z": fdgpt_z,
        "lm_fdgpt_per_tok": fdgpt_per_tok,
        "lm_frac_greedy": float(np.mean(all_greedy)),
        "lm_frac_top10": float(np.mean(all_top10)),
        "lm_frac_tail_p01": float(np.mean(all_tail)),
        "lm_mean_log_rank": float(np.mean(all_lrank)),
    }


@torch.no_grad()
def extract_token_nll_and_ent(
    model,
    ids: list[int],
    device: str,
    max_tokens: int = 1536,
    window: int = 512,
    stride: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Raw per-token NLL (bits) & Shannon entropy H (bits) arrays for W1/KS tests."""
    ids = ids[:max_tokens]
    if len(ids) < 16:
        return np.array([3.0]), np.array([3.0])
    nlls, ents = [], []
    LN2 = math.log(2.0)
    prev_end = 0
    for start in range(0, len(ids), stride):
        end = min(start + window, len(ids))
        chunk = ids[start:end]
        if len(chunk) < 2:
            break
        x = torch.tensor([chunk], dtype=torch.long, device=device)
        logits = model(x).logits[0, :-1].float()
        targets = x[0, 1:]
        logp = F.log_softmax(logits, dim=-1)
        probs = logp.exp()
        tok_nll = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1) / LN2
        tok_ent = -(probs * logp).sum(dim=-1) / LN2
        skip = max(0, prev_end - start - 1) if start > 0 else 0
        nlls.append(tok_nll[skip:].cpu().numpy())
        ents.append(tok_ent[skip:].cpu().numpy())
        prev_end = end
        if end == len(ids):
            break
    return np.concatenate(nlls), np.concatenate(ents)


@torch.no_grad()
def score_dual_context_llr(
    model,
    doc_ids: list[int],
    cot_prefix_ids: list[int],
    sum_prefix_ids: list[int],
    device: str,
) -> dict[str, float]:
    """Zero-shot cognitive-register LLR on the first 256 tokens (bits/token)."""
    body = doc_ids[:256]
    if len(body) < 8:
        return {
            "dual_ctx_cot_ce_bits": 0.0,
            "dual_ctx_sum_ce_bits": 0.0,
            "dual_ctx_llr_cot_minus_sum": 0.0,
        }
    LN2 = math.log(2.0)

    def cond_ce(prefix_ids: list[int]) -> float:
        seq = prefix_ids + body
        inp = torch.tensor([seq], dtype=torch.long, device=device)
        logits = model(inp).logits[0, len(prefix_ids) - 1 : -1, :].float()
        targets = inp[0, len(prefix_ids) :]
        lps = torch.log_softmax(logits, dim=-1)
        nll = -lps.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean().item()
        return float(nll / LN2)

    ce_cot = cond_ce(cot_prefix_ids)
    ce_sum = cond_ce(sum_prefix_ids)
    return {
        "dual_ctx_cot_ce_bits": ce_cot,
        "dual_ctx_sum_ce_bits": ce_sum,
        "dual_ctx_llr_cot_minus_sum": ce_sum - ce_cot,
    }


# ---------------------------------------------------------------------------
# Pure-NumPy / SciPy PanZC, EntZC, and char_wb TF-IDF Inference (Zero Pickle)
# ---------------------------------------------------------------------------
def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def transform_char_wb_tfidf(
    texts: list[str], vocab: dict[str, int], idf: np.ndarray
) -> csr_matrix:
    """Exact sklearn TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5),
    sublinear_tf=True, norm='l2', lowercase=True) transform without pickle."""
    rows, cols, data = [], [], []
    for ri, doc in enumerate(texts):
        s = WS_RE.sub(" ", doc.lower())
        counts: Counter[int] = Counter()
        for w in s.split():
            w = " " + w + " "
            w_len = len(w)
            for n in (3, 4, 5):
                offset = 0
                idx = vocab.get(w[offset : offset + n])
                if idx is not None:
                    counts[idx] += 1
                while offset + n < w_len:
                    offset += 1
                    idx = vocab.get(w[offset : offset + n])
                    if idx is not None:
                        counts[idx] += 1
                if offset == 0:  # sklearn short-word rule: count once only
                    break
        if not counts:
            continue
        c_idxs = sorted(counts.keys())
        vals = np.array([(1.0 + math.log(counts[c])) * idf[c] for c in c_idxs], dtype=np.float64)
        norm = math.sqrt(float(np.dot(vals, vals)))
        if norm > 0.0:
            vals /= norm
        rows.extend([ri] * len(c_idxs))
        cols.extend(c_idxs)
        data.extend(vals.tolist())
    return csr_matrix((data, (rows, cols)), shape=(len(texts), len(idf)), dtype=np.float64)


class LoadedBundleArtifacts:
    """Container for all pickle-free exported weights, TF-IDF, and reference distributions."""

    def __init__(self, artifacts_dir: Path):
        self.artifacts_dir = Path(artifacts_dir)
        self.config = json.loads((self.artifacts_dir / "model_config.json").read_text(encoding="utf-8"))
        w = np.load(self.artifacts_dir / "panzc_entzc_weights.npz")
        self.weights = {k: w[k] for k in w.files}

        tf = json.loads((self.artifacts_dir / "tfidf_vectorizer.json").read_text(encoding="utf-8"))
        self.tfidf_vocab: dict[str, int] = tf["vocabulary"]
        self.tfidf_idf: np.ndarray = self.weights["tfidf_idf"]

        c = np.load(self.artifacts_dir / "deberta_centroids.npz")
        self.centroids: dict[str, np.ndarray] = {k: c[k].astype(np.float64) for k in c.files}

        r = np.load(self.artifacts_dir / "ref_token_dists.npz")
        self.ref_token_dists: dict[str, np.ndarray] = {k: r[k] for k in r.files}

    def predict_panzc_segments(
        self, embs_norm: np.ndarray, seg_texts: list[str]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (p_pan, p_lr_emb, p_mlp_emb, p_lr_tfidf) for each segment."""
        w = self.weights
        z = (embs_norm.astype(np.float64) - w["sc_e_mean"]) / w["sc_e_scale"]

        p_lr_emb = _sigmoid(z @ w["clf_e_coef"].T + w["clf_e_intercept"]).ravel()

        h1 = np.maximum(0.0, z @ w["clf_mlp_W0"] + w["clf_mlp_b0"])
        h2 = np.maximum(0.0, h1 @ w["clf_mlp_W1"] + w["clf_mlp_b1"])
        p_mlp_emb = _sigmoid(h2 @ w["clf_mlp_W2"] + w["clf_mlp_b2"]).ravel()

        X_tf = transform_char_wb_tfidf(seg_texts, self.tfidf_vocab, self.tfidf_idf)
        p_lr_tfidf = _sigmoid(np.asarray(X_tf @ w["clf_t_coef"].T).ravel() + w["clf_t_intercept"][0])

        p_pan = 0.50 * p_lr_emb + 0.20 * p_mlp_emb + 0.30 * p_lr_tfidf
        return p_pan, p_lr_emb, p_mlp_emb, p_lr_tfidf

    def predict_entzc_docs(self, docs: list[dict[str, Any]]) -> np.ndarray:
        """Return EntZC probabilities for each document from its 17 ENT_KEYS."""
        w = self.weights
        X = np.nan_to_num(
            np.array([[float(d.get(k, 0.0) or 0.0) for k in ENT_KEYS] for d in docs], dtype=np.float64)
        )
        z = (X - w["sc_ent_mean"]) / w["sc_ent_scale"]
        return _sigmoid(z @ w["clf_ent_coef"].T + w["clf_ent_intercept"]).ravel()


# ---------------------------------------------------------------------------
# Five-Axis 0-100 Mathematical CoT Closeness Score
# ---------------------------------------------------------------------------
def compute_math_cot_score_100(d: dict[str, Any]) -> dict[str, float]:
    """Exact 5-axis 0-100 Mathematical CoT Distribution Closeness Score."""
    # Axis 1 (25 pts): Token-level NLL & Entropy 1-Wasserstein match to real proprietary CoT
    w1_comb = 0.5 * d["w1_nll_vs_prop"] + 0.5 * d["w1_ent_vs_prop"]
    s_dist = math.exp(-w1_comb / 1.2)

    # Axis 2 (20 pts): Curvature (FDGPT Z near 0), Surprisal Gap near 0, Dual-Context LLR > 0
    s_fd = math.exp(-abs(d["lm_fdgpt_z"]) / 3.0)
    s_gap = math.exp(-abs(d["lm_surprisal_gap_bits"]) / 0.25)
    s_dual = 1.0 / (1.0 + math.exp(-40.0 * d["dual_ctx_llr_cot_minus_sum"]))
    s_dyn = 0.45 * s_fd + 0.30 * s_gap + 0.25 * s_dual

    # Axis 3 (25 pts): Zero-Carbon DeBERTa+TFIDF PanZC + Pure-Entropy EntZC
    s_cls = 0.50 * d["pangram_zc_mean"] + 0.50 * d["entropy_zc_prob"]

    # Axis 4 (15 pts): Cognitive self-doubt / filler density & clause length
    doubt = d["self_corr_per_1k"] + d["raw_filler_per_1k"]
    s_doubt = min(1.0, doubt / 8.0)
    s_sent = math.exp(-abs(d["avg_sent_words"] - 10.5) / 10.0)
    s_cog = 0.65 * s_doubt + 0.35 * s_sent

    # Axis 5 (15 pts): DeBERTa 1024-d Manifold Margin (best real CoT minus best control summary)
    best_cot_cos = max(
        d["cos_to_stolen_gemini3"],
        d["cos_to_stolen_openai"],
        d["cos_to_stolen_anthropic"],
        d["cos_to_ow_qwen3"],
    )
    best_ctrl_cos = max(d["cos_to_ctrl_answer"], d["cos_to_ctrl_carbon_sum"])
    margin = best_cot_cos - best_ctrl_cos
    s_man = max(0.0, min(1.0, (margin + 0.10) / 0.30))

    total = 100.0 * (0.25 * s_dist + 0.20 * s_dyn + 0.25 * s_cls + 0.15 * s_cog + 0.15 * s_man)
    return {
        "math_cot_100": round(total, 2),
        "ax_dist_25": round(25.0 * s_dist, 2),
        "ax_dyn_20": round(20.0 * s_dyn, 2),
        "ax_cls_25": round(25.0 * s_cls, 2),
        "ax_cog_15": round(15.0 * s_cog, 2),
        "ax_man_15": round(15.0 * s_man, 2),
    }


# ---------------------------------------------------------------------------
# End-to-End Inference Runner
# ---------------------------------------------------------------------------
def resolve_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def resolve_qwen_dtype(dtype_arg: str, device: str) -> torch.dtype:
    if dtype_arg == "fp16":
        return torch.float16
    if dtype_arg == "bf16":
        return torch.bfloat16
    if dtype_arg == "fp32":
        return torch.float32
    return torch.float16 if device in ("mps", "cuda") else torch.float32


def score_items(
    items: list[dict[str, Any]],
    bundle: LoadedBundleArtifacts,
    device: str = "auto",
    qwen_dtype_arg: str = "auto",
    local_files_only: bool = False,
    include_diagnostics: bool = False,
) -> list[dict[str, Any]]:
    """Score a list of dicts each containing at least {'text': str}."""
    device = resolve_device(device)
    q_dtype = resolve_qwen_dtype(qwen_dtype_arg, device)

    q_cfg = bundle.config["qwen_scoring_config"]
    d_cfg = bundle.config["deberta_embedding_config"]

    # 1) Qwen/Qwen2.5-0.5B token-level scoring
    qtok = AutoTokenizer.from_pretrained(
        q_cfg["model_id"], revision=q_cfg["hf_revision_sha"], local_files_only=local_files_only
    )
    qmod = (
        AutoModelForCausalLM.from_pretrained(
            q_cfg["model_id"],
            revision=q_cfg["hf_revision_sha"],
            local_files_only=local_files_only,
            dtype=q_dtype,
        )
        .to(device)
        .eval()
    )
    qmod.requires_grad_(False)

    cot_prefix = qtok.encode(COT_PREFIX_STR, add_special_tokens=False)
    sum_prefix = qtok.encode(SUM_PREFIX_STR, add_special_tokens=False)
    prop_nll = bundle.ref_token_dists["prop_nll"]
    prop_ent = bundle.ref_token_dists["prop_ent"]
    g3_nll = bundle.ref_token_dists["g3_nll"]

    scored = [dict(it) for it in items]
    for d in scored:
        txt = d["text"]
        sty = compute_stylometrics(txt)
        ids = qtok.encode(txt, add_special_tokens=False)
        lm = score_token_sequence(qmod, ids, device=device, max_tokens=2048, window=512, stride=256)
        dual = score_dual_context_llr(qmod, ids, cot_prefix, sum_prefix, device=device)
        nlls, ents = extract_token_nll_and_ent(qmod, ids, device=device, max_tokens=1536)

        d.update(sty)
        d.update(lm)
        d.update(dual)
        d["n_qwen_tokens"] = len(ids)
        d["doubt_per_1k"] = round(float(d["self_corr_per_1k"] + d["raw_filler_per_1k"]), 2)
        d["w1_nll_vs_prop"] = round(float(stats.wasserstein_distance(nlls, prop_nll)), 4)
        d["w1_ent_vs_prop"] = round(float(stats.wasserstein_distance(ents, prop_ent)), 4)
        d["w1_nll_vs_g3"] = round(float(stats.wasserstein_distance(nlls, g3_nll)), 4)
        d["ks_nll_vs_prop"] = round(float(stats.ks_2samp(nlls, prop_nll).statistic), 4)

    del qmod
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()

    # 2) DeBERTa-v3-Large embeddings (desklib/ai-text-detector-v1.01 backbone)
    dtok = AutoTokenizer.from_pretrained(
        d_cfg["model_id"], revision=d_cfg["hf_revision_sha"], local_files_only=local_files_only
    )
    cfg = AutoConfig.from_pretrained(
        d_cfg["model_id"], revision=d_cfg["hf_revision_sha"], local_files_only=local_files_only
    )
    safetensors_path = hf_hub_download(
        repo_id=d_cfg["model_id"],
        filename="model.safetensors",
        revision=d_cfg["hf_revision_sha"],
        local_files_only=local_files_only,
    )
    backbone = AutoModel.from_config(cfg)
    sd = load_file(safetensors_path)
    backbone.load_state_dict(
        {k[len("model.") :]: v for k, v in sd.items() if k.startswith("model.")},
        strict=True,
    )
    backbone = backbone.to(device).eval()
    backbone.requires_grad_(False)

    exp_segs: list[str] = []
    exp_seg_map: dict[int, list[int]] = defaultdict(list)
    for di, d in enumerate(scored):
        for stxt in segment_text(d["text"], words_per_seg=200, max_segs=16):
            exp_seg_map[di].append(len(exp_segs))
            exp_segs.append(stxt)

    embs_chunks = []
    with torch.no_grad():
        for i in range(0, len(exp_segs), 16):
            enc = dtok(
                exp_segs[i : i + 16],
                padding=True,
                truncation=True,
                max_length=384,
                return_tensors="pt",
            ).to(device)
            out = backbone(**enc).last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-6)
            embs_chunks.append(pooled.cpu().numpy())
    embs_exp = np.vstack(embs_chunks)
    embs_exp_norm = embs_exp / (np.linalg.norm(embs_exp, axis=1, keepdims=True) + 1e-12)

    del backbone
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()

    # 3) PanZC (3-model ensemble) + EntZC (17-feature pure-entropy LR) + DeBERTa Centroids + 5-axis CoT/100
    p_pan, p_lr_emb, p_mlp_emb, p_lr_tfidf = bundle.predict_panzc_segments(embs_exp_norm, exp_segs)
    p_ent = bundle.predict_entzc_docs(scored)

    out_records = []
    for di, d in enumerate(scored):
        sidxs = exp_seg_map[di]
        d["pangram_zc_mean"] = round(float(np.mean(p_pan[sidxs])), 4)
        d["pangram_zc_seg_ge05"] = round(float(np.mean(p_pan[sidxs] >= 0.5)), 4)
        d["entropy_zc_prob"] = round(float(p_ent[di]), 4)

        demb = embs_exp_norm[sidxs].mean(axis=0).astype(np.float64)
        demb = demb / (np.linalg.norm(demb) + 1e-12)
        cos = {cl: round(float(np.dot(demb, c)), 4) for cl, c in bundle.centroids.items()}
        d["cos_to_stolen_gemini3"] = cos["Stolen_Gemini3_Exact_CoT"]
        d["cos_to_stolen_anthropic"] = cos["Stolen_Anthropic_CoT"]
        d["cos_to_stolen_openai"] = cos["Stolen_OpenAI_CoT"]
        d["cos_to_ow_qwen3"] = cos["OW_Qwen3_CoT"]
        d["cos_to_ctrl_answer"] = cos["Ctrl_Polished_Answer"]
        d["cos_to_ctrl_carbon_sum"] = cos["Ctrl_Carbon_Summary"]

        d.update(compute_math_cot_score_100(d))

        slim = {
            k: (round(float(d[k]), 4) if isinstance(d[k], (int, float)) and k != "words" else d[k])
            for k in KEEP_KEYS
            if k in d
        }
        rec: dict[str, Any] = {
            "kind": d.get("kind", "text"),
            "id": d.get("id"),
            "turn_n": d.get("turn_n"),
            "cot_metrics": slim,
        }
        if include_diagnostics:
            rec["diagnostics"] = {
                "n_segments": len(sidxs),
                "n_qwen_tokens": int(d["n_qwen_tokens"]),
                "n_scored_tokens": int(d.get("n_scored_tokens", 0)),
                "panzc_components": {
                    "lr_emb_mean": round(float(np.mean(p_lr_emb[sidxs])), 6),
                    "mlp_emb_mean": round(float(np.mean(p_mlp_emb[sidxs])), 6),
                    "lr_tfidf_mean": round(float(np.mean(p_lr_tfidf[sidxs])), 6),
                    "ensemble_per_segment": [round(float(x), 6) for x in p_pan[sidxs]],
                },
                "deberta_centroid_cosines": cos,
                "entzc_raw_features": {k: round(float(d.get(k, 0.0) or 0.0), 6) for k in ENT_KEYS},
                "w1_nll_vs_g3": d["w1_nll_vs_g3"],
            }
        out_records.append(rec)
    return out_records


def extract_episode_items(ep: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract episode-level combined trace + every turn >= 30 chars (exact demo logic)."""
    items = []
    all_txt = "\n\n".join(
        t["replay"]
        for t in ep["turns"]
        if (t.get("replay") or "").strip() and not t["replay"].startswith("(No visible reasoning")
    ).strip()
    if len(all_txt) >= 30:
        items.append({"kind": "episode", "id": ep.get("id", "episode"), "turn_n": None, "text": all_txt})
    for t in ep["turns"]:
        txt = (t.get("replay") or "").strip()
        if len(txt) >= 30 and not txt.startswith("(No visible reasoning"):
            items.append({"kind": "turn", "id": ep.get("id", "episode"), "turn_n": t["n"], "text": txt})
    return items


def main():
    ap = argparse.ArgumentParser(description="Standalone PanZC + EntZC + Qwen2.5 + 5-axis CoT/100 scorer.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--episode", type=Path, help="Path to an episode JSON with turns[].replay.")
    src.add_argument("--text-file", type=Path, help="Path to a plain-text reasoning trace.")
    src.add_argument("--json-texts", type=Path, help="Path to JSON list of {'id': ..., 'text': ...}.")
    ap.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    ap.add_argument("--qwen-dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--diagnostics", action="store_true", help="Include intermediate checkpoints.")
    args = ap.parse_args()

    t0 = time.time()
    bundle = LoadedBundleArtifacts(args.artifacts_dir)

    if args.episode:
        ep = json.loads(args.episode.read_text(encoding="utf-8"))
        items = extract_episode_items(ep)
    elif args.text_file:
        items = [{"kind": "text", "id": args.text_file.stem, "turn_n": None, "text": args.text_file.read_text(encoding="utf-8")}]
    else:
        raw = json.loads(args.json_texts.read_text(encoding="utf-8"))
        items = [{"kind": "text", "id": r.get("id", f"item_{i}"), "turn_n": None, "text": r["text"]} for i, r in enumerate(raw)]

    dev = resolve_device(args.device)
    qdt = resolve_qwen_dtype(args.qwen_dtype, dev)
    scored = score_items(
        items,
        bundle=bundle,
        device=dev,
        qwen_dtype_arg=args.qwen_dtype,
        local_files_only=args.local_files_only,
        include_diagnostics=args.diagnostics,
    )

    payload: dict[str, Any] = {
        "device": dev,
        "qwen_dtype": str(qdt),
        "elapsed_s": round(time.time() - t0, 2),
    }
    if args.episode:
        ep_rec = next((r for r in scored if r["kind"] == "episode"), None)
        turn_recs = {str(r["turn_n"]): r for r in scored if r["kind"] == "turn"}
        payload["episode_id"] = ep.get("id")
        payload["task_id"] = ep.get("task_id")
        payload["episode"] = ep_rec
        payload["turns"] = turn_recs
    else:
        payload["items"] = scored

    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Scored {len(scored)} item(s) on {dev} ({qdt}) -> {args.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
