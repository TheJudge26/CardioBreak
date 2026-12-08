"""Demo manifest loading and validation.

The generated ``demo_assets/manifest.json`` is intentionally the only thing the
web app needs to know about the experiment bundle.  When it is absent the app
still starts with the published headline metrics and an empty clip library, so
the presenter can see exactly what is missing before the talk.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from . import config
from .metrics import load_metrics, report_metrics, result_cards

SCHEMA_VERSION = 1
VARIANTS = ("a", "b", "c", "d")


def _deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _safe_relative(assets_dir: Path, relative: str | Path) -> Path:
    root = assets_dir.resolve()
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Asset path escapes the demo asset directory: {relative}") from exc
    return candidate


def _normalize_asset(
    assets_dir: Path,
    asset: Any,
    *,
    default_label: str,
) -> dict[str, Any] | None:
    if not isinstance(asset, dict):
        return None
    path = asset.get("path")
    if not path:
        return None
    try:
        resolved = _safe_relative(assets_dir, str(path))
    except ValueError:
        return None
    score = asset.get("score")
    try:
        score = float(score) if score is not None else None
    except (TypeError, ValueError):
        score = None
    psnr = asset.get("psnr")
    try:
        psnr = float(psnr) if psnr is not None else None
    except (TypeError, ValueError):
        psnr = None
    return {
        "path": str(path),
        "abs_path": str(resolved),
        "exists": resolved.is_file(),
        "label": str(asset.get("label") or default_label),
        "score": score,
        "psnr": psnr,
        "bypassed": bool(asset.get("bypassed", False)),
        "bpm": asset.get("bpm"),
    }


def _normalize_pair(assets_dir: Path, raw: Any, index: int) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    pair_id = str(raw.get("id") or f"pair_{index + 1:02d}")
    fake = _normalize_asset(assets_dir, raw.get("fake"), default_label="Fake")
    real = _normalize_asset(assets_dir, raw.get("real"), default_label="Real")
    attacked_raw = raw.get("attacked")
    attacked: dict[str, dict[str, Any]] = {}
    if isinstance(attacked_raw, dict):
        for variant in VARIANTS:
            item = _normalize_asset(
                assets_dir,
                attacked_raw.get(variant),
                default_label=f"Attacked · {variant.upper()}",
            )
            if item is not None:
                attacked[variant] = item
    if fake is None and real is None and not attacked:
        return None
    return {
        "id": pair_id,
        "label": str(raw.get("label") or pair_id.replace("_", " ").title()),
        "note": str(raw.get("note") or ""),
        "bpm": raw.get("bpm"),
        "fake": fake,
        "real": real,
        "attacked": attacked,
        "has_fake": bool(fake and fake["exists"]),
        "has_real": bool(real and real["exists"]),
        "has_compare": bool(
            fake and fake["exists"] and any(item["exists"] for item in attacked.values())
        ),
    }


def empty_manifest() -> dict[str, Any]:
    return {
        "schema": SCHEMA_VERSION,
        "generated_at": None,
        "assets_dir": str(config.ASSETS_DIR),
        "pairs": [],
        "default_pair": None,
        "default_variant": "b",
        "metrics": report_metrics(),
        "figures": [],
        "notes": [],
    }


class DemoManifest:
    """Validated, immutable view over the demo manifest."""

    def __init__(self, data: dict[str, Any], assets_dir: Path, model_path: Path) -> None:
        self.assets_dir = assets_dir.resolve()
        self.model_path = model_path
        if not isinstance(data.get("metrics"), dict):
            data["metrics"] = report_metrics()
        self.data = data
        self.pairs = data.get("pairs", [])
        self._by_id = {pair["id"]: pair for pair in self.pairs}

    @classmethod
    def load(
        cls,
        assets_dir: str | Path | None = None,
        model_path: str | Path | None = None,
    ) -> "DemoManifest":
        resolved_assets = Path(assets_dir or config.ASSETS_DIR).expanduser().resolve()
        resolved_model = Path(model_path or config.MODEL_PATH).expanduser()
        manifest_path = resolved_assets / config.DEFAULT_MANIFEST_NAME

        data = empty_manifest()
        data["assets_dir"] = str(resolved_assets)
        raw: dict[str, Any] = {}
        if manifest_path.is_file():
            try:
                loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    raw = loaded
            except (OSError, ValueError):
                raw = {}

        if raw:
            data["generated_at"] = raw.get("generated_at")
            data["notes"] = list(raw.get("notes") or [])
            pairs = []
            for index, pair in enumerate(raw.get("pairs") or []):
                normalized = _normalize_pair(resolved_assets, pair, index)
                if normalized is not None:
                    pairs.append(normalized)
            data["pairs"] = pairs
            if raw.get("default_pair") in {pair["id"] for pair in pairs}:
                data["default_pair"] = raw["default_pair"]
            elif pairs:
                data["default_pair"] = pairs[0]["id"]
            default_variant = str(raw.get("default_variant") or "b").lower()
            data["default_variant"] = default_variant if default_variant in VARIANTS else "b"

            raw_metrics = raw.get("metrics")
            if isinstance(raw_metrics, dict) and raw_metrics:
                clean_metrics = {
                    key: value for key, value in raw_metrics.items() if isinstance(value, dict)
                }
                if clean_metrics:
                    data["metrics"] = _deep_update(report_metrics(), copy.deepcopy(clean_metrics))

            figures = []
            for figure in raw.get("figures") or []:
                if not isinstance(figure, dict) or not figure.get("path"):
                    continue
                try:
                    resolved = _safe_relative(resolved_assets, figure["path"])
                except ValueError:
                    continue
                figures.append({
                    "id": str(figure.get("id") or Path(figure["path"]).stem),
                    "title": str(figure.get("title") or Path(figure["path"]).stem),
                    "path": str(figure["path"]),
                    "abs_path": str(resolved),
                    "exists": resolved.is_file(),
                })
            data["figures"] = figures

        manifest = cls(data, resolved_assets, resolved_model)
        manifest._compute_checks()
        return manifest

    def _compute_checks(self) -> None:
        pairs = self.pairs
        has_fake = any(p["has_fake"] for p in pairs)
        has_compare = any(p["has_compare"] for p in pairs)
        self.checks = {
            "camera": {
                "status": "ready",
                "label": "Laptop webcam via browser (getUserMedia)",
                "detail": "Streams directly from your browser over local WebSocket — works on Windows, WSL2, macOS & Linux",
            },
            "model": {
                "status": "ready" if self.model_path.is_file() else "warn",
                "label": (
                    "Face Landmarker model present"
                    if self.model_path.is_file()
                    else "Face Landmarker downloads on first start"
                ),
                "detail": str(self.model_path),
            },
            "clips": {
                "status": "ready" if has_fake else "warn",
                "label": (
                    f"{sum(1 for p in pairs if p['has_fake'])} demo pairs ready"
                    if has_fake
                    else "Live camera mode works without clips"
                ),
                "detail": (
                    "Local clips in demo_assets/clips"
                    if has_fake
                    else "Optional: run python -m ui.prepare_demo --drive <drive folder> to add clips for detector/attack acts"
                ),
            },
            "attack": {
                "status": "ready" if has_compare else "warn",
                "label": (
                    f"{sum(1 for p in pairs if p['has_compare'])} attacked pairs ready"
                    if has_compare
                    else "Live camera mode works without attack pairs"
                ),
                "detail": (
                    "Ready for the Act 3 score flip"
                    if has_compare
                    else "Optional: run python -m ui.prepare_demo --drive <drive folder> to add attack pairs for Act 3"
                ),
            },
            "metrics": {
                "status": "ready",
                "label": (
                    "Measured results loaded"
                    if any(
                        self.data.get("metrics", {}).get(key, {}).get("source") == "measured"
                        for key in ("m1", "m2", "m3", "m4")
                    )
                    else "Published report metrics"
                ),
                "detail": (
                    "Read from saved JSON artifacts"
                    if any(
                        self.data.get("metrics", {}).get(key, {}).get("source") == "measured"
                        for key in ("m1", "m2", "m3", "m4")
                    )
                    else "Embedded fallback from REPORT.md"
                ),
            },
            "figures": {
                "status": "ready",
                "label": (
                    f"{sum(1 for f in self.data.get('figures', []) if f.get('exists'))} result figures available"
                    if any(f.get("exists") for f in self.data.get("figures", []))
                    else "Built-in Act 4 charts ready"
                ),
                "detail": (
                    "Optional PNGs plus charts rendered from the loaded metrics"
                    if any(f.get("exists") for f in self.data.get("figures", []))
                    else "Rendered from metrics; optional PNGs were not copied"
                ),
            },
        }

    @property
    def default_pair(self) -> dict[str, Any] | None:
        pair_id = self.data.get("default_pair")
        if pair_id and pair_id in self._by_id:
            return self._by_id[pair_id]
        return self.pairs[0] if self.pairs else None

    def get_pair(self, pair_id: str | None) -> dict[str, Any] | None:
        if pair_id:
            return self._by_id.get(pair_id)
        return self.default_pair

    def resolve(self, pair_id: str | None, kind: str, variant: str | None = None) -> dict[str, Any] | None:
        """Return a runtime source descriptor for a manifest asset."""
        # The camera is independent of the clip pack: Act 1 must work even when
        # prepare_demo has not copied a single video.
        if kind == "camera":
            return {
                "mode": "camera",
                "title": "Laptop camera",
                "detail": "MediaPipe Face Landmarker · live rPPG",
            }
        if kind == "live_attack":
            chosen = (variant or self.data.get("default_variant") or "b").lower()
            if chosen not in VARIANTS:
                chosen = "b"
            return {
                "mode": "live_attack",
                "variant": chosen,
                "title": "Live camera · pulse injection",
                "detail": f"Variant {chosen.upper()} · real-time feathered skin modulation",
            }
        if kind == "live_stress":
            return {
                "mode": "live_stress",
                "title": "Live camera · M4 compression stress",
                "detail": "Clean vs compressed real-time bitrate & window sweep",
            }
        explicit = pair_id is not None
        pair = self.get_pair(pair_id)
        if pair is None:
            return None
        if kind == "compare":
            chosen = (variant or self.data.get("default_variant") or "b").lower()
            while True:
                attacked = pair.get("attacked", {}).get(chosen)
                fake = pair.get("fake")
                if fake and fake["exists"] and attacked and attacked["exists"]:
                    break
                if explicit:
                    return None
                alternative = self._first_pair_with_compare(chosen)
                if alternative is None or alternative is pair:
                    return None
                pair = alternative
            return {
                "mode": "compare",
                "title": pair["label"],
                "detail": f"Variant {chosen.upper()} · lossless pulse injection",
                "pair_id": pair["id"],
                "variant": chosen,
                "left_path": fake["abs_path"],
                "right_path": attacked["abs_path"],
                "left_label": "Original fake",
                "right_label": f"Attacked · {chosen.upper()}",
                "left_score": fake["score"],
                "right_score": attacked["score"],
                "psnr": attacked["psnr"],
                "left_bpm": fake.get("bpm") or pair.get("bpm"),
                "right_bpm": attacked.get("bpm") or pair.get("bpm"),
            }
        if kind in ("fake", "real"):
            asset = pair.get(kind)
            if not asset or not asset["exists"]:
                if explicit:
                    return None
                alternative = next(
                    (
                        candidate
                        for candidate in self.pairs
                        if candidate.get(kind) and candidate[kind]["exists"]
                    ),
                    None,
                )
                if alternative is None:
                    return None
                pair = alternative
                asset = pair[kind]
            return {
                "mode": "clip",
                "title": pair["label"],
                "detail": asset["label"],
                "pair_id": pair["id"],
                "clip_kind": kind,
                "path": asset["abs_path"],
                "score": asset["score"],
                "label": asset["label"],
            }
        return None

    def _first_pair_with_compare(self, variant: str) -> dict[str, Any] | None:
        for candidate in self.pairs:
            fake = candidate.get("fake")
            attacked = candidate.get("attacked", {}).get(variant)
            if fake and fake["exists"] and attacked and attacked["exists"]:
                return candidate
        return None

    def public(self) -> dict[str, Any]:
        """JSON-safe payload for the browser (no absolute paths)."""
        pairs = []
        for pair in self.pairs:
            attacked = {
                key: {
                    "exists": item["exists"],
                    "score": item["score"],
                    "psnr": item["psnr"],
                    "bypassed": item["bypassed"],
                }
                for key, item in pair["attacked"].items()
            }

            def clip_public(asset: dict[str, Any] | None) -> dict[str, Any] | None:
                if asset is None:
                    return None
                return {
                    "exists": asset["exists"],
                    "score": asset["score"],
                    "label": asset["label"],
                }

            pairs.append({
                "id": pair["id"],
                "label": pair["label"],
                "note": pair["note"],
                "bpm": pair["bpm"],
                "has_fake": pair["has_fake"],
                "has_real": pair["has_real"],
                "has_compare": pair["has_compare"],
                "fake": clip_public(pair["fake"]),
                "real": clip_public(pair["real"]),
                "attacked": attacked,
            })
        return {
            "schema": SCHEMA_VERSION,
            "generated_at": self.data.get("generated_at"),
            "default_pair": (self.default_pair or {}).get("id"),
            "default_variant": self.data.get("default_variant", "b"),
            "pairs": pairs,
            "metrics": self.data.get("metrics", report_metrics()),
            "result_cards": result_cards(self.data.get("metrics", report_metrics())),
            "figures": [
                {"id": f["id"], "title": f["title"], "exists": f["exists"]}
                for f in self.data.get("figures", [])
            ],
            "checks": self.checks,
            "notes": self.data.get("notes", []),
        }


def build_manifest_data(
    assets_dir: str | Path,
    pairs: list[dict[str, Any]],
    metrics: dict[str, Any] | None = None,
    figures: list[dict[str, Any]] | None = None,
    default_variant: str = "b",
    notes: list[str] | None = None,
) -> dict[str, Any]:
    """Assemble the on-disk manifest payload used by ``prepare_demo``."""
    return {
        "schema": SCHEMA_VERSION,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "assets_dir": str(Path(assets_dir).resolve()),
        "pairs": pairs,
        "default_pair": pairs[0]["id"] if pairs else None,
        "default_variant": default_variant if default_variant in VARIANTS else "b",
        "metrics": metrics or load_metrics(),
        "figures": figures or [],
        "notes": notes or [],
    }
