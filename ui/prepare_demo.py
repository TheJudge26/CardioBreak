"""Prepare a self-contained demo pack from the CardioBreak experiment bundle.

Examples
--------
    python -m ui.prepare_demo --drive "G:/My Drive/CardioBreak_Data"
    python -m ui.prepare_demo --drive ../CardioBreak_Data --max-pairs 2
    python -m ui.prepare_demo --drive data --no-copy --no-download-model

The script copies a handful of clips and figures into ``demo_assets/`` and
writes ``demo_assets/manifest.json``.  The web app never reads Google Drive
during the presentation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from . import config
from .manifest import DemoManifest, build_manifest_data
from .metrics import load_metrics

FIGURE_TITLES = {
    "fig1_m1_hr_ci": "M1 · Heart-rate error with subject CIs",
    "fig2_m2_ablation": "M2 · Detector feature ablation",
    "fig3_m3_attack_collapse": "M3 · Attack AUC collapse",
    "fig4_m4_bitrate_sweep": "M4 · H.264 bitrate sweep",
    "fig5_m4_window_corneal": "M4 · Window and corneal results",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare the CardioBreak demo asset pack")
    parser.add_argument("--drive", default=None, help="CardioBreak_Data / Google Drive folder")
    parser.add_argument("--dataset", default=None, help="DFD / FaceForensics dataset folder")
    parser.add_argument("--injected", default=None, help="Injected attack samples folder")
    parser.add_argument("--assets", default=str(config.ASSETS_DIR), help="Output demo_assets folder")
    parser.add_argument("--max-pairs", type=int, default=2, help="Number of demo pairs to copy")
    parser.add_argument("--variant", default="b", choices=["a", "b", "c", "d"], help="Preferred attack variant")
    parser.add_argument("--m2", default=None, help="Explicit m2/detector results JSON")
    parser.add_argument("--m3", default=None, help="Explicit m3/attack results JSON")
    parser.add_argument("--m4", default=None, help="Explicit m4/benchmark results JSON")
    parser.add_argument("--ubfc", default=None, help="Explicit UBFC results JSON")
    parser.add_argument("--no-copy", action="store_true", help="Write the manifest without copying files")
    parser.add_argument("--no-download-model", action="store_true", help="Do not download the Face Landmarker model")
    parser.add_argument("--check-camera", action="store_true", help="Test whether the camera opens")
    parser.add_argument("--check-only", action="store_true", help="Inspect the existing demo pack and exit")
    parser.add_argument("--detector-weights", default=None, help="Existing portable DFD weights JSON to copy")
    parser.add_argument(
        "--export-detector", action="store_true",
        help="Fit/export the 51-feature DFD model from cached m2_roi_signals (no raw video extraction)",
    )
    parser.add_argument("--roi-cache", default=None, help="M2 ROI cache folder for --export-detector")
    return parser.parse_args()


def _first_existing(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _find_results(drive: Path, project: Path, explicit: str | None, names: tuple[str, ...]) -> Path | None:
    if explicit:
        path = Path(explicit).expanduser()
        return path if path.is_file() else None
    candidates: list[Path] = []
    for base in (drive, drive / "cache", project, project / "cache", project / "data", project / "data" / "cache"):
        for name in names:
            candidates.append(base / name)
    return _first_existing(candidates)


def _load_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError):
        return {}


def _prepare_detector_weights(
    drive: Path,
    assets_dir: Path,
    *,
    weights_path: str | None = None,
    export: bool = False,
    roi_cache: str | None = None,
    no_copy: bool = False,
) -> Path | None:
    """Copy a validated portable model, or explicitly fit one from the M2 cache."""
    from deepfake_detector import export_detector_from_roi_cache, load_detector_weights

    target = assets_dir / "models" / "dfd_detector.json"
    if export:
        if no_copy:
            raise ValueError("--export-detector cannot be combined with --no-copy")
        cache = Path(roi_cache).expanduser() if roi_cache else drive / "cache" / "m2_roi_signals"
        result = export_detector_from_roi_cache(cache, target)
        print(f"  detector:  exported {result['num_videos']} DFD clips / {result['num_windows']} windows")
        print(f"             identity-disjoint CV ROC-AUC: {result['video_roc_auc']:.4f}")
        return target
    candidates = (
        [Path(weights_path).expanduser()] if weights_path else
        [drive / "models" / "dfd_detector.json", config.DETECTOR_WEIGHTS_PATH]
    )
    source = _first_existing(candidates)
    if source is None:
        if weights_path:
            raise ValueError(f"Detector weights not found: {weights_path}")
        print("  detector:  proxy only; use --export-detector with cache/m2_roi_signals to train DFD weights")
        return None
    load_detector_weights(source)
    if not no_copy and source.resolve() != target.resolve():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    print(f"  detector:  {'validated' if no_copy else 'copied'} {source.name}")
    return target if not no_copy else source


def _build_dataset_index(dataset_root: Path | None) -> tuple[dict[str, dict], dict[tuple[str, str], dict]]:
    if dataset_root is None or not dataset_root.is_dir():
        return {}, {}
    try:
        from deepfake_detector import discover_dfd_dataset

        clips = discover_dfd_dataset(dataset_root)
    except Exception as exc:
        print(f"  ! Could not index dataset: {exc}")
        return {}, {}
    by_id = {str(clip["video_id"]): clip for clip in clips}
    originals: dict[tuple[str, str], dict] = {}
    for clip in clips:
        if int(clip.get("label", 0)) == 0:
            originals[(str(clip["source_id"]), str(clip["scene"]))] = clip
    return by_id, originals


def _locate_fake(video_id: str, dataset_root: Path | None, by_id: dict[str, dict]) -> Path | None:
    if video_id in by_id:
        return Path(by_id[video_id]["video_path"])
    if dataset_root is not None:
        candidate = dataset_root / video_id
        if candidate.is_file():
            return candidate
    return None


def _locate_real(
    fake_path: Path | None,
    dataset_root: Path | None,
    originals: dict[tuple[str, str], dict],
) -> Path | None:
    if fake_path is None:
        return None
    if dataset_root is not None:
        try:
            from deepfake_detector import parse_video_identity_metadata

            meta = parse_video_identity_metadata(fake_path, dataset_root=dataset_root)
        except Exception:
            meta = None
        if meta is not None:
            key = (str(meta["source_id"]), str(meta["scene"]))
            if key in originals:
                return Path(originals[key]["video_path"])
            if dataset_root is not None:
                stem = f"{meta['source_id']}__{meta['scene']}"
                for suffix in (".mp4", ".avi", ".mkv", ".mov"):
                    for candidate in dataset_root.rglob(stem + suffix):
                        if candidate.is_file() and "manipulated" not in str(candidate).lower():
                            return candidate
    return None


def _safe_stem(video_id: str) -> str:
    return Path(video_id.replace("/", "__")).stem


def _locate_attacked(injected_root: Path | None, video_id: str, variant: str) -> Path | None:
    if injected_root is None or not injected_root.is_dir():
        return None
    stem = _safe_stem(video_id)
    base_stem = Path(video_id).stem
    direct = [
        injected_root / variant / f"{stem}_{variant}.mkv",
        injected_root / variant / f"{stem}_{variant}.mp4",
        injected_root / f"{stem}_{variant}.mkv",
        injected_root / f"{base_stem}_{variant}.mkv",
    ]
    for candidate in direct:
        if candidate.is_file():
            return candidate
    v_low = variant.lower().strip()
    base_low = base_stem.lower()
    variant_re = re.compile(rf"(?:^|[_\-.])(?:variant[_\-]?)?{re.escape(v_low)}(?:$|[_\-.])")
    for candidate in sorted(injected_root.rglob("*.mkv")):
        name = candidate.stem.lower()
        if base_low not in name:
            continue
        remaining = name.replace(base_low, "", 1)
        if candidate.parent.name.lower() == v_low or variant_re.search(remaining):
            return candidate
    return None


def _copy_asset(source: Path | None, destination: Path, *, no_copy: bool) -> bool:
    if source is None or not source.is_file():
        return False
    if no_copy:
        return True
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size == source.stat().st_size:
        return True
    try:
        shutil.copy2(source, destination)
        return True
    except OSError as exc:
        print(f"  ! Could not copy {source.name}: {exc}")
        return False


def _figure_entries(drive: Path, assets_dir: Path, no_copy: bool) -> list[dict[str, Any]]:
    sources: list[Path] = []
    for root in (drive / "figures", drive, config.PROJECT_ROOT / "figures"):
        if root.is_dir():
            for candidate in sorted(root.glob("*.png")):
                if candidate.name.startswith("fig") and candidate not in sources:
                    sources.append(candidate)
    figures: list[dict[str, Any]] = []
    for source in sources:
        stem = source.stem
        title = FIGURE_TITLES.get(stem, stem.replace("_", " ").title())
        target = assets_dir / "figures" / source.name
        copied = _copy_asset(source, target, no_copy=no_copy)
        figures.append({
            "id": stem,
            "title": title,
            "path": f"figures/{source.name}",
            "exists": source.is_file() and (copied or no_copy),
        })
    return figures


def _variant_sort_key(variant: str, preferred: str) -> tuple[int, str]:
    order = [preferred] + [item for item in ("b", "a", "c", "d") if item != preferred]
    try:
        return (order.index(variant), variant)
    except ValueError:
        return (99, variant)


def _build_pairs(
    *,
    drive: Path,
    dataset_root: Path | None,
    injected_root: Path | None,
    assets_dir: Path,
    attack: dict[str, Any],
    detector: dict[str, Any],
    preferred_variant: str,
    max_pairs: int,
    no_copy: bool,
) -> list[dict[str, Any]]:
    by_id, originals = _build_dataset_index(dataset_root)
    clean_scores = {
        str(item.get("video_id")): item.get("mean_prob")
        for item in detector.get("clean_video_predictions", [])
        if isinstance(item, dict)
    }
    variants = attack.get("variants", {})
    if not isinstance(variants, dict) or not variants:
        return []

    grouped: dict[str, dict[str, Any]] = {}
    for variant in ("a", "b", "c", "d"):
        payload = variants.get(f"variant_{variant}")
        if not isinstance(payload, dict):
            continue
        for record in payload.get("clips", []):
            if not isinstance(record, dict) or not record.get("video_id"):
                continue
            video_id = str(record["video_id"])
            grouped.setdefault(video_id, {"records": {}, "score": 0.0})
            grouped[video_id]["records"][variant] = record
            grouped[video_id]["score"] += float(record.get("prob_drop") or 0.0)

    ranked = sorted(grouped.items(), key=lambda item: item[1]["score"], reverse=True)
    pairs: list[dict[str, Any]] = []
    used_scenes: set[tuple[str, str]] = set()

    for video_id, bundle in ranked:
        if len(pairs) >= max_pairs:
            break
        records = bundle["records"]
        variant = next(
            (v for v in sorted(records, key=lambda item: _variant_sort_key(item, preferred_variant))
             if _locate_attacked(injected_root, video_id, v) is not None),
            None,
        )
        if variant is None:
            continue
        fake_path = _locate_fake(video_id, dataset_root, by_id)
        real_path = _locate_real(fake_path, dataset_root, originals)
        if fake_path is None:
            continue
        meta = None
        if dataset_root is not None:
            try:
                from deepfake_detector import parse_video_identity_metadata

                meta = parse_video_identity_metadata(fake_path, dataset_root=dataset_root)
            except Exception:
                meta = None
            if meta is not None:
                scene_key = (str(meta["source_id"]), str(meta["scene"]))
                if scene_key in used_scenes:
                    continue
                used_scenes.add(scene_key)

        pair_index = len(pairs) + 1
        pair_id = f"pair_{pair_index:02d}"
        pair_label = Path(video_id).stem
        if meta is not None:
            scene = str(meta["scene"]).replace("_", " ").replace("-", " ").title()
            pair_label = f"{scene} · {meta['source_id']} → {meta['target_id']}"

        fake_target = assets_dir / "clips" / f"{pair_id}_fake{fake_path.suffix.lower()}"
        fake_ok = _copy_asset(fake_path, fake_target, no_copy=no_copy)
        real_asset = None
        if real_path is not None:
            real_target = assets_dir / "clips" / f"{pair_id}_real{real_path.suffix.lower()}"
            if _copy_asset(real_path, real_target, no_copy=no_copy):
                real_asset = {
                    "path": f"clips/{real_target.name}",
                    "label": "Real source clip",
                    "score": clean_scores.get(str(_relative_id(real_path, dataset_root))),
                }

        attacked_assets: dict[str, Any] = {}
        for record_variant, record in records.items():
            attacked_path = _locate_attacked(injected_root, video_id, record_variant)
            if attacked_path is None:
                continue
            target = assets_dir / "clips" / f"{pair_id}_attacked_{record_variant}{attacked_path.suffix.lower()}"
            if _copy_asset(attacked_path, target, no_copy=no_copy):
                attacked_assets[record_variant] = {
                    "path": f"clips/{target.name}",
                    "label": f"Attacked · {record_variant.upper()}",
                    "score": record.get("attacked_prob"),
                    "psnr": record.get("mean_psnr_db"),
                    "bypassed": bool(record.get("bypassed", False)),
                    "bpm": record.get("bpm"),
                }

        if not attacked_assets and not fake_ok:
            continue

        chosen = attacked_assets.get(variant, next(iter(attacked_assets.values()), {}))
        drop = bundle.get("score", 0.0)
        note = (
            f"clean {float(records[variant].get('clean_prob') or 0):.2f} → "
            f"attacked {float(records[variant].get('attacked_prob') or 0):.2f} · "
            f"{float(records[variant].get('mean_psnr_db') or 0):.2f} dB"
            if variant in records
            else f"drop score {drop:.3f}"
        )
        clean_prob = records.get(variant, {}).get("clean_prob")
        pairs.append({
            "id": pair_id,
            "label": pair_label,
            "note": note,
            "bpm": chosen.get("bpm") or records.get(variant, {}).get("bpm"),
            "fake": {
                "path": f"clips/{fake_target.name}",
                "label": "Clean deepfake",
                "score": clean_scores.get(video_id) if clean_prob is None else clean_prob,
            } if fake_ok else None,
            "real": real_asset,
            "attacked": attacked_assets,
        })
        print(f"  + {pair_id}: {pair_label} ({len(attacked_assets)} attacked variant(s))")

    return pairs


def _relative_id(path: Path, dataset_root: Path | None) -> str:
    if dataset_root is not None:
        try:
            return path.relative_to(dataset_root).as_posix()
        except ValueError:
            pass
    return path.as_posix()


def _check_camera(camera_index: int) -> bool:
    try:
        import cv2

        # Match PreviewWorker: DirectShow is the reliable Windows backend.
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
        for backend in backends:
            capture = cv2.VideoCapture(camera_index, backend)
            try:
                if capture.isOpened():
                    ret, _ = capture.read()
                    if ret:
                        return True
            finally:
                capture.release()
        return False
    except Exception:
        return False


def _check_pack(assets_dir: Path, *, check_camera: bool) -> int:
    manifest_path = assets_dir / config.DEFAULT_MANIFEST_NAME
    if not manifest_path.is_file():
        print(f"! No demo pack at {manifest_path}")
        print("  Run: python -m ui.prepare_demo --drive <CardioBreak_Data>")
        return 1

    manifest = DemoManifest.load(assets_dir=assets_dir)
    fake_pairs = [pair for pair in manifest.pairs if pair["has_fake"]]
    compare_pairs = [pair for pair in manifest.pairs if pair["has_compare"]]
    figures = [figure for figure in manifest.data.get("figures", []) if figure.get("exists")]
    measured = [
        key
        for key in ("m1", "m2", "m3", "m4")
        if manifest.data.get("metrics", {}).get(key, {}).get("source") == "measured"
    ]

    print("CardioBreak demo pack check")
    print(f"  manifest:  {manifest_path}")
    print(f"  pairs:     {len(fake_pairs)} with a fake clip / {len(compare_pairs)} with a comparison")
    print(f"  model:     {'present' if manifest.model_path.is_file() else 'missing (downloads on first camera start)'}")
    print(f"  metrics:   {', '.join(measured) if measured else 'REPORT.md fallback values'}")
    print(f"  figures:   {len(figures)} PNGs")
    camera_ok = True
    if check_camera:
        camera_ok = _check_camera(config.CAMERA_INDEX)
        print(f"  camera:    {'ready' if camera_ok else 'not available'} (index {config.CAMERA_INDEX})")
    for key in ("clips", "attack", "model", "figures"):
        check = manifest.checks.get(key)
        if check and check["status"] != "ready":
            print(f"  ! {check['label']}: {check['detail']}")

    if not fake_pairs:
        print("\nNot demo-ready: Acts 2 and 3 need at least one fake clip.")
        return 1
    if not compare_pairs:
        print("\nNot demo-ready: Act 3 needs one original/attacked pair.")
        return 1
    if check_camera and not camera_ok:
        print("\nNot demo-ready: the camera did not return a frame.")
        return 1
    print("\nDemo-ready. Start the console with:  python -m ui")
    return 0


def main() -> int:
    args = _parse_args()
    project = config.PROJECT_ROOT
    assets_dir = Path(args.assets).expanduser().resolve()
    assets_dir.mkdir(parents=True, exist_ok=True)
    (assets_dir / "clips").mkdir(exist_ok=True)
    (assets_dir / "figures").mkdir(exist_ok=True)

    if args.check_only:
        return _check_pack(assets_dir, check_camera=args.check_camera)

    if args.drive:
        drive = Path(args.drive).expanduser()
    else:
        candidates = config.data_root_candidates()
        drive = next((path for path in candidates if path.exists()), candidates[-1])
    if not drive.exists():
        print(f"! Data folder not found: {drive}")
        print("  Pass --drive <CardioBreak_Data folder> or set CARDIOBREAK_DATA.")

    dataset_root = Path(args.dataset).expanduser() if args.dataset else drive / "dfd_dataset"
    if not dataset_root.is_dir():
        dataset_root = None
    injected_root = Path(args.injected).expanduser() if args.injected else None
    if injected_root is None:
        for candidate in (drive / "injected_samples", project / "data" / "injected_samples"):
            if candidate.is_dir():
                injected_root = candidate
                break

    m2_path = _find_results(drive, project, args.m2, ("m2_results.json", "detector_results.json"))
    m3_path = _find_results(drive, project, args.m3, ("m3_results.json", "attack_results.json"))
    m4_path = _find_results(drive, project, args.m4, ("m4_results.json", "benchmark_results.json"))
    ubfc_path = _find_results(drive, project, args.ubfc, ("ubfc_results.json",))

    detector = _load_json(m2_path)
    attack = _load_json(m3_path)
    benchmark = _load_json(m4_path)
    ubfc = _load_json(ubfc_path)

    print("CardioBreak demo pack")
    print(f"  drive:     {drive}")
    print(f"  dataset:   {dataset_root or 'not found'}")
    print(f"  injected:  {injected_root or 'not found'}")
    print(f"  m2 JSON:   {m2_path or 'not found'}")
    print(f"  m3 JSON:   {m3_path or 'not found'}")
    print(f"  m4 JSON:   {m4_path or 'not found'}")
    print(f"  assets:    {assets_dir}")

    metrics = load_metrics(m2_path, m3_path, m4_path, ubfc_path)
    pairs = _build_pairs(
        drive=drive,
        dataset_root=dataset_root,
        injected_root=injected_root,
        assets_dir=assets_dir,
        attack=attack,
        detector=detector,
        preferred_variant=args.variant,
        max_pairs=max(1, args.max_pairs),
        no_copy=args.no_copy,
    )
    figures = _figure_entries(drive, assets_dir, no_copy=args.no_copy)

    notes: list[str] = []
    if not pairs:
        notes.append(
            "No demo pairs were prepared. The console still runs with the report metrics; "
            "point --drive at CardioBreak_Data to copy clips."
        )
    if not any(v.get("source") == "measured" for v in metrics.values()):
        notes.append("Metrics fall back to REPORT.md headline values.")

    manifest = build_manifest_data(
        assets_dir=assets_dir,
        pairs=pairs,
        metrics=metrics,
        figures=figures,
        default_variant=args.variant,
        notes=notes,
    )
    manifest_path = assets_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nWrote {manifest_path}")
    print(f"  pairs:   {len(pairs)}")
    print(f"  figures: {sum(1 for figure in figures if figure.get('exists'))}")
    print(f"  metrics: " + ", ".join(f"{key}={value.get('source')}" for key, value in metrics.items()))

    if not args.no_download_model:
        try:
            from rppg_core import ensure_face_landmarker_model

            ensure_face_landmarker_model(config.MODEL_PATH, auto_download=True)
            print(f"  model:   {config.MODEL_PATH}")
        except Exception as exc:
            print(f"  ! Could not prepare the Face Landmarker model: {exc}")
    if args.check_camera:
        ok = _check_camera(config.CAMERA_INDEX)
        print(f"  camera:  {'ready' if ok else 'not available'} (index {config.CAMERA_INDEX})")

    try:
        _prepare_detector_weights(
            drive, assets_dir,
            weights_path=args.detector_weights,
            export=args.export_detector,
            roi_cache=args.roi_cache,
            no_copy=args.no_copy,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"  ! Could not prepare trained DFD weights: {exc}")
        return 1

    print("\nNext:  python -m ui")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
