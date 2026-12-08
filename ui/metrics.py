"""Normalize saved CardioBreak results into a single UI-friendly schema.

The presenter console must be able to run from the published report numbers even
when the Google Drive result bundle is not mounted.  Every metric therefore
carries a ``source`` flag: ``"measured"`` when it was read from a saved JSON
artifact, or ``"report"`` when the embedded headline numbers were used.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any


REPORT_METRICS: dict[str, Any] = {
    "m1": {
        "source": "report",
        "window": "15s",
        "n_subjects": 8,
        "gate": 5.0,
        "methods": {
            "Green": {"mae": 5.40, "ci": [3.19, 7.59]},
            "CHROM": {"mae": 3.06, "ci": [1.90, 4.30]},
            "POS": {"mae": 2.73, "ci": [1.65, 3.94]},
        },
    },
    "m2": {
        "source": "report",
        "n_clips": 122,
        "n_components": 5,
        "gate": 0.65,
        "ablation": [
            {"key": "coherence", "label": "Coherence", "auc": 0.5516},
            {"key": "coherence_sync", "label": "Coherence + PLV", "auc": 0.6247},
            {
                "key": "coherence_plus_pivot",
                "label": "Coherence + PLV + Pivot",
                "auc": 0.6685,
            },
        ],
        "final": {
            "auc": 0.6685,
            "ci": [0.5671, 0.7677],
            "accuracy": 0.6230,
            "accuracy_ci": [0.5556, 0.6991],
            "fold_mean": 0.6664,
            "fold_std": 0.0991,
        },
    },
    "m3": {
        "source": "report",
        "clean_auc": 0.6685,
        "gate": 0.65,
        "amplitude": 0.8,
        "variants": {
            "a": {
                "key": "variant_a",
                "label": "A · Sine",
                "mechanism": "uniform rigid sinusoid",
                "bypass": 0.361,
                "bypass_ci": [0.105, 0.710],
                "auc": 0.6129,
                "auc_ci": [0.4851, 0.7632],
                "drop": 0.0556,
                "psnr": 54.35,
            },
            "b": {
                "key": "variant_b",
                "label": "B · HRV",
                "mechanism": "continuous-phase HRV drift",
                "bypass": 0.389,
                "bypass_ci": [0.156, 0.667],
                "auc": 0.5976,
                "auc_ci": [0.4655, 0.7429],
                "drop": 0.0710,
                "psnr": 54.35,
            },
            "c": {
                "key": "variant_c",
                "label": "C · Jitter",
                "mechanism": "per-patch phase & amplitude jitter",
                "bypass": 0.361,
                "bypass_ci": [0.194, 0.611],
                "auc": 0.5871,
                "auc_ci": [0.4556, 0.7417],
                "drop": 0.0815,
                "psnr": 54.35,
            },
            "d": {
                "key": "variant_d",
                "label": "D · Arterial harmonic",
                "mechanism": "dicrotic-notch second harmonic with respiratory modulation",
                "bypass": None,
                "bypass_ci": None,
                "auc": None,
                "auc_ci": None,
                "drop": None,
                "psnr": None,
            },
        },
    },
    "m4": {
        "source": "report",
        "gate": 0.65,
        "bitrate": [
            {"kbps": 4000, "auc": 0.5903, "fpr": 0.667},
            {"kbps": 2000, "auc": 0.5694, "fpr": 0.500},
            {"kbps": 1000, "auc": 0.6111, "fpr": 0.417},
            {"kbps": 500, "auc": 0.5764, "fpr": 0.500},
            {"kbps": 250, "auc": 0.5694, "fpr": 0.583},
        ],
        "window": [
            {"sec": 10, "auc": 0.6026, "accuracy": 0.5600},
            {"sec": 30, "auc": 0.4615, "accuracy": 0.5200},
        ],
        "corneal": {
            "iou_auc": 0.5078,
            "ncc_auc": 0.4375,
            "median_iris_px": 17.6,
            "n_clips": 20,
        },
    },
}


def report_metrics() -> dict[str, Any]:
    """Return a mutable deep copy of the published headline metrics."""
    return copy.deepcopy(REPORT_METRICS)


def _finite(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _ci(item: dict[str, Any], key: str = "ci") -> list[float] | None:
    low = _finite(item.get("ci_low"))
    high = _finite(item.get("ci_high"))
    if low is None or high is None:
        return None
    return [low, high]


def _read_json(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    try:
        resolved = Path(path)
        if not resolved.is_file():
            return {}
        payload = json.loads(resolved.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _merge_m1(metrics: dict[str, Any], ubfc: dict[str, Any]) -> None:
    windows = ubfc.get("windows")
    if not isinstance(windows, dict) or not windows:
        return
    window_key = "15s" if "15s" in windows else next(iter(windows))
    window = windows.get(window_key)
    if not isinstance(window, dict):
        return
    methods = window.get("methods")
    if not isinstance(methods, dict):
        return
    extracted: dict[str, dict[str, Any]] = {}
    for name in ("Green", "CHROM", "POS"):
        item = methods.get(name)
        if not isinstance(item, dict):
            continue
        point = _finite(item.get("point_estimate", item.get("mae")))
        if point is None:
            continue
        extracted[name] = {"mae": point, "ci": _ci(item)}
    if not extracted:
        return
    metrics["m1"] = {
        "source": "measured",
        "window": window_key,
        "n_subjects": int(window.get("num_subjects") or metrics["m1"]["n_subjects"]),
        "gate": 5.0,
        "methods": extracted,
    }


def _merge_m2(metrics: dict[str, Any], detector: dict[str, Any], benchmark: dict[str, Any]) -> None:
    models = detector.get("models")
    if not isinstance(models, dict) or not models:
        return
    order = (
        ("coherence_logreg", "coherence", "Coherence"),
        ("coherence_sync_logreg", "coherence_sync", "Coherence + PLV"),
        (
            "coherence_plus_pivot_logreg",
            "coherence_plus_pivot",
            "Coherence + PLV + Pivot",
        ),
    )
    ablation: list[dict[str, Any]] = []
    final_auc = None
    final_acc = None
    n_clips = None
    for key, short_key, label in order:
        item = models.get(key)
        if not isinstance(item, dict):
            continue
        auc = _finite(item.get("video_roc_auc"))
        if auc is None:
            continue
        ablation.append({"key": short_key, "label": label, "auc": auc})
        final_auc = auc
        final_acc = _finite(item.get("video_accuracy"))
        n_clips = int(item.get("num_videos") or n_clips or 0) or n_clips
    if not ablation:
        return
    prior_final = metrics["m2"]["final"]
    boot = benchmark.get("bootstraps", {}).get("m2", {}) if isinstance(benchmark, dict) else {}
    auc_ci = None
    acc_ci = None
    if isinstance(boot, dict):
        auc_ci = _ci(boot.get("video_roc_auc_ci", {}))
        acc_ci = _ci(boot.get("video_accuracy_ci", {}))
    metrics["m2"] = {
        "source": "measured",
        "n_clips": n_clips or prior_final.get("n_clips", 0),
        "n_components": metrics["m2"]["n_components"],
        "gate": 0.65,
        "ablation": ablation,
        "final": {
            "auc": final_auc,
            "ci": auc_ci or prior_final.get("ci"),
            "accuracy": final_acc,
            "accuracy_ci": acc_ci or prior_final.get("accuracy_ci"),
            "fold_mean": prior_final.get("fold_mean"),
            "fold_std": prior_final.get("fold_std"),
        },
    }


def _merge_m3(metrics: dict[str, Any], attack: dict[str, Any], benchmark: dict[str, Any]) -> None:
    variants_in = attack.get("variants")
    if not isinstance(variants_in, dict) or not variants_in:
        return
    clean_auc = _finite(attack.get("clean_video_roc_auc")) or metrics["m3"]["clean_auc"]
    boot = benchmark.get("bootstraps", {}).get("m3", {}) if isinstance(benchmark, dict) else {}
    variants: dict[str, Any] = {}
    for short, key, label, mechanism in (
        ("a", "variant_a", "A · Sine", "uniform rigid sinusoid"),
        ("b", "variant_b", "B · HRV", "continuous-phase HRV drift"),
        ("c", "variant_c", "C · Jitter", "per-patch phase & amplitude jitter"),
        ("d", "variant_d", "D · Arterial harmonic", "dicrotic-notch harmonic + respiratory modulation"),
    ):
        item = variants_in.get(key)
        if not isinstance(item, dict):
            continue
        auc = _finite(item.get("attacked_video_roc_auc"))
        if auc is None:
            continue
        bypass = _finite(item.get("bypass_rate"))
        drop = _finite(item.get("auc_drop"))
        psnr = _finite(item.get("mean_psnr_db"))
        boot_item = boot.get(key, {}) if isinstance(boot, dict) else {}
        variants[short] = {
            "key": key,
            "label": label,
            "mechanism": mechanism,
            "bypass": bypass,
            "bypass_ci": _ci(boot_item.get("bypass_rate_ci", {})) if boot_item else None,
            "auc": auc,
            "auc_ci": _ci(boot_item.get("attacked_roc_auc_ci", {})) if boot_item else None,
            "drop": drop,
            "psnr": psnr,
        }
    if not variants:
        return
    metrics["m3"] = {
        "source": "measured",
        "clean_auc": clean_auc,
        "gate": 0.65,
        "amplitude": _finite(attack.get("amplitude")) or 0.8,
        "variants": variants,
    }


def _merge_m4(metrics: dict[str, Any], m4: dict[str, Any]) -> None:
    changed = False
    bitrates_in = m4.get("bitrate_sweep", {}).get("bitrates", {})
    bitrate: list[dict[str, Any]] = []
    if isinstance(bitrates_in, dict):
        for item in bitrates_in.values():
            if not isinstance(item, dict):
                continue
            kbps = _finite(item.get("bitrate_kbps"))
            auc = _finite(item.get("roc_auc"))
            if kbps is None or auc is None:
                continue
            fpr = _finite(item.get("false_positive_rate"))
            bitrate.append({"kbps": int(kbps), "auc": auc, "fpr": fpr})
    if bitrate:
        bitrate.sort(key=lambda row: row["kbps"], reverse=True)
        metrics["m4"]["bitrate"] = bitrate
        changed = True

    windows_in = m4.get("window_sweep", {}).get("windows", {})
    windows: list[dict[str, Any]] = []
    if isinstance(windows_in, dict):
        for item in windows_in.values():
            if not isinstance(item, dict):
                continue
            sec = _finite(item.get("window_sec"))
            auc = _finite(item.get("video_roc_auc"))
            if sec is None or auc is None:
                continue
            windows.append({
                "sec": int(sec),
                "auc": auc,
                "accuracy": _finite(item.get("video_accuracy")),
            })
    if windows:
        windows.sort(key=lambda row: row["sec"])
        metrics["m4"]["window"] = windows
        changed = True

    corneal = m4.get("corneal_study")
    if isinstance(corneal, dict):
        iou = _finite(corneal.get("iou_roc_auc"))
        ncc = _finite(corneal.get("ncc_roc_auc"))
        iris = _finite(corneal.get("median_iris_width_px"))
        n_clips = _finite(corneal.get("num_clips", corneal.get("n_pairs")))
        if iou is not None or ncc is not None:
            metrics["m4"]["corneal"] = {
                "iou_auc": iou,
                "ncc_auc": ncc,
                "median_iris_px": iris,
                "n_clips": int(n_clips) if n_clips is not None else None,
            }
            changed = True

    if changed:
        metrics["m4"]["source"] = "measured"


def load_metrics(
    detector_path: str | Path | None = None,
    attack_path: str | Path | None = None,
    benchmark_path: str | Path | None = None,
    ubfc_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load saved result JSONs and merge them over the published fallback numbers."""
    metrics = report_metrics()
    detector = _read_json(detector_path)
    attack = _read_json(attack_path)
    benchmark = _read_json(benchmark_path)

    m4_payload: dict[str, Any] = {}
    if benchmark:
        m4_payload = benchmark
    ubfc_payload = _read_json(ubfc_path)
    if not ubfc_payload and isinstance(benchmark.get("ubfc"), dict):
        ubfc_payload = benchmark["ubfc"]

    if detector:
        _merge_m2(metrics, detector, benchmark)
    if attack:
        _merge_m3(metrics, attack, benchmark)
    if m4_payload:
        _merge_m4(metrics, m4_payload)
    if ubfc_payload:
        _merge_m1(metrics, ubfc_payload)

    return metrics


def _card_number(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def result_cards(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the four presenter cards from normalized metrics."""
    m1 = _as_dict(metrics.get("m1"))
    m2 = _as_dict(metrics.get("m2"))
    m3 = _as_dict(metrics.get("m3"))
    m4 = _as_dict(metrics.get("m4"))
    pos = _as_dict(_as_dict(m1.get("methods")).get("POS"))
    final = _as_dict(m2.get("final"))
    variants = _as_dict(m3.get("variants"))
    best = max(
        (v for v in variants.values() if isinstance(v, dict) and v.get("auc") is not None),
        key=lambda v: _card_number(v.get("bypass"), -1.0),
        default={},
    )
    corneal = _as_dict(m4.get("corneal"))
    best_bypass = _card_number(best.get("bypass"), 0.389)
    if best_bypass > 1.0:
        best_bypass /= 100.0
    best_auc = _card_number(best.get("auc"), 0.5976)
    best_psnr = _card_number(best.get("psnr"), 54.35)
    best_label = str(best.get("label") or "B · HRV")
    return [
        {
            "id": "m1",
            "tag": "M1",
            "title": "Pulse extraction",
            "value": f"{_card_number(pos.get('mae'), 2.73):.2f}",
            "unit": "BPM MAE",
            "detail": f"POS · {m1.get('window', '15s')} · gate ≤ {_card_number(m1.get('gate'), 5.0):.1f}",
        },
        {
            "id": "m2",
            "tag": "M2",
            "title": "Matched detector",
            "value": f"{_card_number(final.get('auc'), 0.6685):.4f}",
            "unit": "ROC-AUC",
            "detail": f"{m2.get('n_clips', 122)} clips · gate ≥ {_card_number(m2.get('gate'), 0.65):.2f}",
        },
        {
            "id": "m3",
            "tag": "M3",
            "title": "Pulse injection",
            "value": f"{best_bypass * 100:.1f}",
            "unit": "% bypass",
            "detail": f"{best_label} · AUC {best_auc:.4f} · {best_psnr:.2f} dB",
        },
        {
            "id": "m4",
            "tag": "M4",
            "title": "Stress tests",
            "value": f"{_card_number(corneal.get('iou_auc'), 0.5078):.2f}",
            "unit": "corneal AUC",
            "detail": "compression + window + corneal cues fail",
        },
    ]
