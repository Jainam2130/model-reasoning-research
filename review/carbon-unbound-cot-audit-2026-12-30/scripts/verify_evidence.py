#!/usr/bin/env python3
"""Offline verification script for review/carbon-unbound-cot-audit-2026-12-30/evidence/.
Requires only the Python 3 standard library. Verifies all key quantitative claims
in README.md, FORENSIC-AUDIT-PREVIOUS.md, and METHOD-AND-BENCHMARKS.md directly
from the packaged JSON/JSONL evidence files.
"""
from __future__ import annotations

import json
from pathlib import Path

EVID_DIR = Path(__file__).resolve().parent.parent / "evidence"


def main():
    # 1. Verify paired N=16 Carbon validation stats
    ps = json.loads((EVID_DIR / "paired_stats_val16_report.json").read_text(encoding="utf-8"))
    sub = ps["subset_summary"]
    assert sub["all_acc"] == "16/16", f"Expected 16/16, got {sub['all_acc']}"
    assert sub["th0_acc"] == "8/8", f"Expected 8/8 strict th=0, got {sub['th0_acc']}"
    assert sub["th0_mean_cot100"] > sub["all_mean_cot100"], "Expected strict th=0 subset >= overall mean"
    comp16 = ps["comparisons"]["val16_vs_naive_control"]
    assert comp16["n_paired"] == 16
    sig_count = sum(1 for m in comp16["metrics"] if m["p_holm"] < 0.05)
    assert sig_count == 8, f"Expected 8/8 Holm-Bonferroni significant metrics, got {sig_count}/8"
    print(f"[PASS] N=16 paired Carbon validation: acc={sub['all_acc']}, strict th=0={sub['th0_acc']} (mean CoT/100={sub['th0_mean_cot100']}), Holm-Bonferroni sig={sig_count}/8")

    # 2. Verify leaderboard ordering (Unbound beats Naive Control & Carbon Provider Summary)
    lb = json.loads((EVID_DIR / "math_cot_leaderboard.json").read_text(encoding="utf-8"))
    sweep_by_arm = {a["arm"]: a for a in lb["sweep_and_ultrahard_arms"]}
    val_by_arm = {a["arm"]: a for a in lb["val16_and_insys_arms"]}
    assert sweep_by_arm["Unbound_T07_2shot"]["mean_math_cot_100"] > 75.0
    assert val_by_arm["Unbound_InSys_T07"]["mean_math_cot_100"] > 75.0
    assert val_by_arm["Carbon_LOW_Naive_Control"]["mean_math_cot_100"] < 50.0
    assert val_by_arm["REF_Ctrl_Carbon_Summary"]["mean_math_cot_100"] < 20.0
    print(
        f"[PASS] Leaderboard verified: Unbound_T07_2shot={sweep_by_arm['Unbound_T07_2shot']['mean_math_cot_100']}, "
        f"Unbound_InSys_T07={val_by_arm['Unbound_InSys_T07']['mean_math_cot_100']}, "
        f"ArmS3={val_by_arm['ArmS3_key_prefill']['mean_math_cot_100']}, "
        f"Naive={val_by_arm['Carbon_LOW_Naive_Control']['mean_math_cot_100']}, "
        f"CarbonSummary={val_by_arm['REF_Ctrl_Carbon_Summary']['mean_math_cot_100']}"
    )

    # 3. Verify 65k mega-token frontier benchmark
    f65 = json.loads((EVID_DIR / "frontier_65k_summary.json").read_text(encoding="utf-8"))
    u_ok = sum(1 for r in f65["per_problem"] if r["arms"]["Carbon_LOW_Unbound_InSys_Replay"]["correct"])
    u_th0 = sum(1 for r in f65["per_problem"] if r["arms"]["Carbon_LOW_Unbound_InSys_Replay"]["thoughts_tokens"] == 0)
    h_ok = sum(1 for r in f65["per_problem"] if r["arms"]["Carbon_HIGH_65k"]["correct"])
    f03_u = next(r for r in f65["per_problem"] if r["id"] == "F03_5x5_walled_hamiltonian")["arms"]["Carbon_LOW_Unbound_InSys_Replay"]
    assert u_ok == 3 and u_th0 == 3 and h_ok == 2
    assert f03_u["cand_tokens"] > 50000 and f03_u["thoughts_tokens"] == 0
    print(f"[PASS] 65k Frontier benchmark: Unbound={u_ok}/3 (th=0: {u_th0}/3, F03={f03_u['cand_tokens']} visible tok) vs Carbon HIGH={h_ok}/3")

    # 4. Verify real coding-agent harness (minidb)
    ch = json.loads((EVID_DIR / "coding_harness_summary.json").read_text(encoding="utf-8"))
    ch_by = {a["arm"]: a for a in ch["arms"]}
    cu = ch_by["Carbon_LOW_Unbound_Agnostic_Replay"]
    chigh = ch_by["Carbon_HIGH_native"]
    assert cu["all_18_passed"] and cu["total_thoughts_tokens"] == 0 and cu["th0_turns"] == cu["n_turns"]
    assert cu["wall_time_s"] < chigh["wall_time_s"] / 3.0
    print(f"[PASS] Real coding harness (minidb 18 tests): Unbound={cu['final_passed']}/18 (th=0: {cu['th0_turns']}/{cu['n_turns']}, {cu['wall_time_s']}s) vs HIGH ({chigh['wall_time_s']}s, {chigh['total_thoughts_tokens']} hidden tok)")

    # 5. Verify real MuJoCo robotics live runs
    rob = json.loads((EVID_DIR / "mujoco_robotics_summary.json").read_text(encoding="utf-8"))
    live = rob["live_unbound_replay_runs"]
    assert len(live) == 3
    tot_turns = sum(v["telemetry"]["n_turns"] for v in live.values())
    tot_th0 = sum(v["telemetry"]["th0_turns"] for v in live.values())
    tot_pass = sum(1 for v in live.values() if v["finish"]["pass"])
    assert tot_pass == 3 and tot_th0 == tot_turns and tot_turns == 30
    print(f"[PASS] Live MuJoCo robotics runs: {tot_pass}/3 PASS, strict th=0 on {tot_th0}/{tot_turns} turns (0 aborts)")

    # 6. Verify 6 sample traces JSONL are strictly th=0 and verified exact
    samples = [json.loads(line) for line in (EVID_DIR / "sample_traces_th0.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(samples) == 6
    assert all(s["verified_correct"] and s["telemetry"]["thoughts_tokens"] == 0 for s in samples)
    print(f"[PASS] Sample traces JSONL: {len(samples)}/6 verified exact with thoughts_tokens == 0")

    print("\nALL OFFLINE EVIDENCE CHECKS PASSED.")


if __name__ == "__main__":
    main()
