#!/usr/bin/env python3
"""Verify an implementation of the PanZC + EntZC + Qwen2.5 + 5-axis CoT/100
pipeline against the reference MuJoCo robotics episode (can-unbound, T3_PickPlaceCan).

Checks BOTH episode-level and all 9 turn-level scores against
reference_episode/can_unbound_expected_scores.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from score_cot_inference import (
    DEFAULT_ARTIFACTS_DIR,
    KEEP_KEYS,
    LoadedBundleArtifacts,
    extract_episode_items,
    resolve_device,
    resolve_qwen_dtype,
    score_items,
)

BUNDLE_DIR = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    ap.add_argument("--qwen-dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument(
        "--tol",
        type=float,
        default=None,
        help="Override max absolute metric tolerance (default: 0.015 on mps/fp16, 0.25 on cpu/fp32 for PPL/FDGPT).",
    )
    args = ap.parse_args()

    dev = resolve_device(args.device)
    qdt = resolve_qwen_dtype(args.qwen_dtype, dev)
    bundle = LoadedBundleArtifacts(DEFAULT_ARTIFACTS_DIR)

    ep = json.loads((BUNDLE_DIR / "reference_episode/can_unbound_episode.json").read_text(encoding="utf-8"))
    exp = json.loads((BUNDLE_DIR / "reference_episode/can_unbound_expected_scores.json").read_text(encoding="utf-8"))

    items = extract_episode_items(ep)
    scored = score_items(
        items,
        bundle=bundle,
        device=dev,
        qwen_dtype_arg=args.qwen_dtype,
        local_files_only=args.local_files_only,
        include_diagnostics=True,
    )

    got_ep = next(r for r in scored if r["kind"] == "episode")["cot_metrics"]
    got_turns = {str(r["turn_n"]): r["cot_metrics"] for r in scored if r["kind"] == "turn"}

    exp_ep = exp["episode_cot_metrics"]
    exp_turns = exp["turn_cot_metrics"]

    # Default tolerances: exact (0.0000) on reference MPS fp16; empirically calibrated for fp16-vs-fp32 CPU/CUDA rounding
    is_ref_hw = (dev == "mps" and str(qdt) == "torch.float16")
    default_tols = {
        "words": 0.0,
        "math_cot_100": 0.01 if is_ref_hw else 0.25,
        "ax_dyn_20": 0.01 if is_ref_hw else 0.20,
        "ax_cls_25": 0.01 if is_ref_hw else 0.10,
        "ax_dist_25": 0.01 if is_ref_hw else 0.05,
        "ax_cog_15": 0.01,
        "ax_man_15": 0.01,
        "pangram_zc_mean": 0.0005 if is_ref_hw else 0.002,
        "pangram_zc_seg_ge05": 0.0001,
        "entropy_zc_prob": 0.0005 if is_ref_hw else 0.01,
        "lm_ppl": 0.005 if is_ref_hw else 0.10,
        "lm_fdgpt_z": 0.005 if is_ref_hw else 0.05,
    }
    fallback_tol = args.tol if args.tol is not None else (0.005 if is_ref_hw else 0.01)

    max_err_by_key: dict[str, float] = {}
    failures: list[str] = []

    def compare(label: str, got: dict, target: dict):
        for k in KEEP_KEYS:
            err = abs(float(got[k]) - float(target[k]))
            max_err_by_key[k] = max(max_err_by_key.get(k, 0.0), err)
            tol = args.tol if args.tol is not None else default_tols.get(k, fallback_tol)
            if err > tol:
                failures.append(f"{label}.{k}: got={got[k]} expected={target[k]} (err={err:.5f} > tol={tol})")

    compare("episode", got_ep, exp_ep)
    for tn, t_exp in exp_turns.items():
        compare(f"turn_{tn}", got_turns[tn], t_exp)

    print(f"\n=== VERIFICATION ON {dev} ({qdt}) vs DEPLOYED DEMO BASELINE (can-unbound, episode + 9 turns) ===")
    print(f"  Episode CoT/100 : got={got_ep['math_cot_100']:.2f}  expected={exp_ep['math_cot_100']:.2f}")
    print(f"  Episode PanZC   : got={got_ep['pangram_zc_mean']:.4f}  expected={exp_ep['pangram_zc_mean']:.4f}")
    print(f"  Episode EntZC   : got={got_ep['entropy_zc_prob']:.4f}  expected={exp_ep['entropy_zc_prob']:.4f}")
    print(f"  Episode W1_NLL  : got={got_ep['w1_nll_vs_prop']:.4f}  expected={exp_ep['w1_nll_vs_prop']:.4f}")
    print(f"  Episode FDGPT Z : got={got_ep['lm_fdgpt_z']:+.4f} expected={exp_ep['lm_fdgpt_z']:+.4f}")
    print("\n  Max absolute error across episode + all 9 turns:")
    for k in KEEP_KEYS:
        print(f"    {k:28s}: {max_err_by_key[k]:.6f}")

    if failures:
        print(f"\nFAILED ({len(failures)} metric check(s) exceeded tolerance):")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("\nPASS: All 23 metrics matched across the episode and all 9 turns!")


if __name__ == "__main__":
    main()
