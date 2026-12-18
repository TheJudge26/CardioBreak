# -*- coding: utf-8 -*-
"""Print a compact summary of the tracked, audited result JSON files."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def main() -> None:
    print("CardioBreak saved results (from docs/results/)")

    ubfc = load("roadmap_ubfc_6_gt.json")
    print("\n=== UBFC-rPPG single clip 6-gt ===")
    print(f"  clip={ubfc.get('clip')} | windows={ubfc.get('windows')}")
    for method in ("Green", "CHROM", "POS"):
        m = ubfc["metrics"].get(method)
        if m:
            print(f"  {method:5s}: MAE={m['mae']:.2f} BPM (RMSE {m['rmse']:.2f})")

    roadmap = load("roadmap_step31_step33.json")
    mod = roadmap["step_3_1_modulation"]
    print("\n=== Step 3.1 additive vs multiplicative attack ===")
    print(f"  clean video ROC-AUC={mod['clean_video_roc_auc']:.4f} | amplitude={mod['amplitude']}")
    for name, item in mod["variants"].items():
        add = item["additive"]
        mul = item["multiplicative"]
        print(
            f"  {name}: paired={item['num_paired']} | "
            f"additive bypass={add['bypass_rate']*100:.1f}% AUC={add['attacked_video_roc_auc']:.4f} PSNR={add['mean_psnr_db']:.2f} | "
            f"multiplicative bypass={mul['bypass_rate']*100:.1f}% AUC={mul['attacked_video_roc_auc']:.4f} PSNR={mul['mean_psnr_db']:.2f}"
        )

    comp = roadmap["step_3_3_compression"]
    total = pulse = detector = 0
    print("\n=== Step 3.3 H.264 survival grid ===")
    for name, item in comp["variants"].items():
        v_pulse = v_det = v_total = 0
        for bitrate, block in item["by_bitrate"].items():
            v_total += len(block["amplitudes"])
            v_pulse += sum(bool(x) for x in block["pulse_survives"])
            v_det += sum(bool(x) for x in block["detector_survives"])
        total += v_total
        pulse += v_pulse
        detector += v_det
        print(f"  {name}: points={v_total} | pulse survives={v_pulse}/{v_total} | detector survives={v_det}/{v_total}")
    print(f"  TOTAL: {total} points | pulse survives={pulse}/{total} | detector survives={detector}/{total}")

    defense = load("step42_spoof_defense.json")
    print("\n=== Step 4.2 spoof-aware counter-defense ===")
    print(f"  clean videos={defense.get('num_clean_videos')} | identity components={defense.get('num_identity_components')}")
    clean = defense["clean"]
    print(
        f"  clean: 51-feature AUC={clean['baseline']['roc_auc']:.4f} | "
        f"61-feature AUC={clean['spoof_aware']['roc_auc']:.4f}"
    )
    for name, item in defense["attacked"].items():
        print(
            f"  {name}: 51-feature AUC={item['baseline']['roc_auc']:.4f} | "
            f"61-feature AUC={item['spoof_aware']['roc_auc']:.4f}"
        )
    print("\nFull tables, intervals and methods: REPORT.md")


if __name__ == "__main__":
    main()
