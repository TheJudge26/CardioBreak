"""rPPG-Based Deepfake Detector (DFD / FaceForensics++ c23).

Implements:
- Dataset discovery, identity parsing, and matched real/fake pair selection
- Connected-component dual-identity graph partitioning (zero identity leakage)
- Multi-ROI (forehead, left cheek, right cheek) RGB caching & broadband POS extraction
- Pairwise Welch Magnitude-Squared Coherence features (cardiac + residual bands)
- Multi-band pivot spectral features (log-PSD ratio, spectral entropy, PAPR, ROI BPM disagreement)
- Scaled Logistic Regression & SVM classifiers with video-level majority voting
- Go/No-Go gate verification: video-level ROC-AUC >= 0.65
"""

from __future__ import annotations

from collections import defaultdict, deque
import hashlib
from inspect import signature
import json
import math
import os
from pathlib import Path
import random
import re

import cv2
import numpy as np
from scipy import signal
from scipy.special import expit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from rppg_core import (
    ensure_face_landmarker_model,
    extract_chrom,
    extract_multi_roi_rgb_signals,
)


ROI_NAMES = ("forehead", "left_cheek", "right_cheek")
ROI_PAIRS = (
    ("forehead", "left_cheek"),
    ("forehead", "right_cheek"),
    ("left_cheek", "right_cheek"),
)

CARDIAC_BAND_HZ = (0.7, 3.0)
RESIDUAL_BAND_LOW_HZ = 3.0
RESIDUAL_BAND_HIGH_HZ = 14.0
ROC_AUC_GATE = 0.65
ROI_CACHE_VERSION = 2

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov"}
DFD_MANIPULATED_RE = re.compile(
    r"^(?P<target>[A-Za-z0-9]+)_(?P<source>[A-Za-z0-9]+)__(?P<scene>.+?)__(?P<tag>[^.]+)$"
)
DFD_ORIGINAL_RE = re.compile(r"^(?P<actor>[A-Za-z0-9]+)__(?P<scene>.+)$")
FFPP_PAIR_RE = re.compile(r"^(?P<target>[A-Za-z0-9]+)_(?P<source>[A-Za-z0-9]+)$")

# Corpus prefixes are applied before identity graph construction so numeric
# IDs from DFD and FaceForensics++ can never become one connected component.
DFD_CORPUS = "DFD"
FFPP_CORPUS = "FF++"
CORPUS_ID_PREFIXES = {DFD_CORPUS: "dfd_", FFPP_CORPUS: "ffpp_"}

COHERENCE_FEATURE_NAMES = tuple(
    f"{r1}_{r2}_{stat}"
    for r1, r2 in ROI_PAIRS
    for stat in (
        "cardiac_mean",
        "cardiac_max",
        "cardiac_csd_peak_coh",
        "residual_mean",
        "residual_max",
        "cardiac_minus_residual",
    )
)

SYNC_FEATURE_NAMES = tuple(
    f"{r1}_{r2}_{stat}"
    for r1, r2 in ROI_PAIRS
    for stat in ("plv", "xcorr_zero", "xcorr_max_signed", "xcorr_max_abs")
)

PIVOT_FEATURE_NAMES = tuple(
    f"{roi}_{stat}"
    for roi in ROI_NAMES
    for stat in (
        "band_ratio_0.7_1.5",
        "band_ratio_1.5_3.0",
        "band_ratio_3.0_6.0",
        "band_ratio_6.0_14.0",
        "cardiac_spectral_entropy",
        "cardiac_papr",
        "broadband_spectral_entropy",
    )
)

DETECTOR_FEATURE_NAMES = COHERENCE_FEATURE_NAMES + SYNC_FEATURE_NAMES + PIVOT_FEATURE_NAMES
DETECTOR_WEIGHTS_SCHEMA = 1


# ============================================================
# CONNECTED-COMPONENT DUAL-IDENTITY GRAPH SPLITTING
# ============================================================


def _extract_pair_fields(item, index: int) -> tuple[str, str, int | None]:
    """Extract (source_id, target_id, optional_label) from tuple/list/dict pair entries."""
    if isinstance(item, dict):
        if "source_id" not in item or "target_id" not in item:
            raise ValueError(
                f"Pair entry at index {index} dict must contain 'source_id' and 'target_id'"
            )
        source_id = str(item["source_id"]).strip()
        target_id = str(item["target_id"]).strip()
        raw_label = item.get("label", item.get("y"))
        label = None if raw_label is None else int(raw_label)
    elif isinstance(item, (tuple, list)) and len(item) >= 2:
        source_id = str(item[0]).strip()
        target_id = str(item[1]).strip()
        label = int(item[2]) if len(item) >= 3 and item[2] is not None else None
    else:
        raise ValueError(
            f"Pair entry at index {index} must be (source_id, target_id) or dict"
        )

    if not source_id or not target_id:
        raise ValueError(f"Empty identity ID in pair entry at index {index}")

    return source_id, target_id, label


def _find_connected_components(parsed_pairs: list[tuple[str, str, int | None]]):
    """Group sample indices into undirected connected identity components via BFS."""
    id_to_samples = defaultdict(list)
    adjacency = defaultdict(set)

    for sample_idx, (source_id, target_id, _) in enumerate(parsed_pairs):
        id_to_samples[source_id].append(sample_idx)
        if target_id != source_id:
            id_to_samples[target_id].append(sample_idx)
        adjacency[source_id].add(target_id)
        adjacency[target_id].add(source_id)

    visited_ids = set()
    components = []
    sample_component_ids = np.full(len(parsed_pairs), -1, dtype=np.int64)

    for identity in sorted(adjacency):
        if identity in visited_ids:
            continue

        comp_ids = set()
        queue = deque([identity])
        visited_ids.add(identity)

        while queue:
            current = queue.popleft()
            comp_ids.add(current)
            for neighbor in adjacency[current]:
                if neighbor not in visited_ids:
                    visited_ids.add(neighbor)
                    queue.append(neighbor)

        sample_indices = sorted(
            {idx for node in comp_ids for idx in id_to_samples[node]}
        )
        comp_idx = len(components)
        for idx in sample_indices:
            sample_component_ids[idx] = comp_idx

        components.append(
            {
                "component_id": comp_idx,
                "identities": comp_ids,
                "sample_indices": sample_indices,
            }
        )

    return components, sample_component_ids


def split_by_connected_identities(pairs, n_splits: int = 5, seed: int = 42):
    """Split video samples so connected (source_id, target_id) components never leak across folds.

    Returns a list of (train_indices, test_indices) tuples where train and test
    sets share zero source or target identities.
    """
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("n_splits must be an integer >= 2")

    if pairs is None or len(pairs) == 0:
        raise ValueError("pairs cannot be empty")

    parsed_pairs = [_extract_pair_fields(item, i) for i, item in enumerate(pairs)]
    components, _ = _find_connected_components(parsed_pairs)

    if len(components) < n_splits:
        raise ValueError(
            f"Cannot create {n_splits} identity-disjoint folds from only "
            f"{len(components)} connected identity component(s)."
        )

    rng = random.Random(seed)
    rng.shuffle(components)
    # Assign larger components first for balanced fold sizes (LPT scheduling).
    components.sort(key=lambda c: len(c["sample_indices"]), reverse=True)

    has_labels = all(entry[2] is not None for entry in parsed_pairs)
    global_pos_rate = (
        sum(1 for entry in parsed_pairs if entry[2] == 1) / len(parsed_pairs)
        if has_labels
        else 0.5
    )
    fold_samples = [[] for _ in range(n_splits)]
    fold_identities = [set() for _ in range(n_splits)]
    fold_pos_counts = [0 for _ in range(n_splits)]

    for comp in components:
        indices = comp["sample_indices"]
        if has_labels:
            comp_pos = sum(1 for idx in indices if parsed_pairs[idx][2] == 1)
            target_fold = min(
                range(n_splits),
                key=lambda f: (
                    len(fold_samples[f]),
                    abs(
                        ((fold_pos_counts[f] + comp_pos) / (len(fold_samples[f]) + len(indices)))
                        - global_pos_rate
                    ),
                    f,
                ),
            )
            fold_pos_counts[target_fold] += comp_pos
        else:
            target_fold = min(
                range(n_splits),
                key=lambda f: (len(fold_samples[f]), f),
            )

        fold_samples[target_fold].extend(indices)
        fold_identities[target_fold].update(comp["identities"])

    all_indices = set(range(len(parsed_pairs)))
    folds = []
    for fold_idx in range(n_splits):
        test_list = sorted(fold_samples[fold_idx])
        test_set = set(test_list)
        train_list = sorted(all_indices - test_set)

        test_ids = fold_identities[fold_idx]
        train_ids = set().union(
            *(fold_identities[j] for j in range(n_splits) if j != fold_idx)
        )
        overlap = test_ids & train_ids
        if overlap:
            raise AssertionError(f"Identity leakage detected across folds: {overlap}")

        folds.append(
            (
                np.asarray(train_list, dtype=np.int64),
                np.asarray(test_list, dtype=np.int64),
            )
        )

    return folds


# ============================================================
# DFD / FF++ DATASET PARSING & MATCHED SUBSET SELECTION
# ============================================================


def parse_video_identity_metadata(
    video_path: Path, dataset_root: Path | None = None
) -> dict | None:
    """Parse DFD or FaceForensics++ identity metadata from a video path."""
    path = Path(video_path)
    stem = path.stem
    relative = path.relative_to(dataset_root) if dataset_root is not None else path
    rel_id = relative.as_posix()
    # Workspace/temporary-directory names may contain "fake" or "real";
    # only directories inside the dataset carry label information.
    parts_lower = [part.lower() for part in relative.parts[:-1]]
    if any("ubfc" in part for part in parts_lower):
        return None

    is_manipulated_dir = any(
        any(tok in part for tok in ("manipulated", "fake", "deepfakes", "faceswap"))
        for part in parts_lower
    )
    is_original_dir = any(
        any(tok in part for tok in ("original", "real")) for part in parts_lower
    )
    is_ffpp_layout = any(part == "original_sequences" for part in parts_lower) or any(
        part == "manipulated_sequences" for part in parts_lower
    )
    corpus = DFD_CORPUS
    match_key = None

    m_dfd_fake = DFD_MANIPULATED_RE.match(stem)
    if m_dfd_fake:
        target_id = m_dfd_fake.group("target")
        source_id = m_dfd_fake.group("source")
        scene = m_dfd_fake.group("scene")
        clip_tag = m_dfd_fake.group("tag")
        label = 1
        match_key = target_id
    else:
        m_dfd_orig = DFD_ORIGINAL_RE.match(stem)
        if m_dfd_orig and not is_manipulated_dir:
            actor_id = m_dfd_orig.group("actor")
            target_id = actor_id
            source_id = actor_id
            scene = m_dfd_orig.group("scene")
            clip_tag = "original"
            label = 0
            match_key = target_id
        else:
            m_ffpp = FFPP_PAIR_RE.match(stem)
            if m_ffpp and is_manipulated_dir:
                target_id = m_ffpp.group("target")
                source_id = m_ffpp.group("source")
                corpus = FFPP_CORPUS
                scene = target_id
                match_key = target_id
                try:
                    manip_idx = parts_lower.index("manipulated_sequences")
                    clip_tag = relative.parts[manip_idx + 1]
                except (ValueError, IndexError):
                    clip_tag = path.parent.name
                label = 1
            elif is_original_dir and not is_manipulated_dir and is_ffpp_layout and stem.isdecimal():
                actor_id = stem
                target_id = actor_id
                source_id = actor_id
                scene = target_id
                clip_tag = "original"
                label = 0
                corpus = FFPP_CORPUS
                match_key = target_id
            else:
                return None

    if match_key is None:
        match_key = target_id

    return {
        "video_id": rel_id,
        "video_path": str(path),
        "label": int(label),
        "target_id": str(target_id),
        "source_id": str(source_id),
        "scene": str(scene),
        "clip_tag": str(clip_tag),
        "corpus": corpus,
        "match_key": str(match_key),
    }


def discover_dfd_dataset(dataset_root: str | Path) -> list[dict]:
    """Recursively discover and parse real/fake clips under dataset_root."""
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    clips = []
    for candidate in sorted(root.rglob("*")):
        if not candidate.is_file():
            continue
        if candidate.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        parsed = parse_video_identity_metadata(candidate, dataset_root=root)
        if parsed is not None:
            clips.append(parsed)

    if not clips:
        raise RuntimeError(
            f"No valid real/manipulated video clips parsed under: {root}"
        )

    return clips


def roi_cache_dir_for_clip(cache_dir: str | Path, clip: dict) -> Path:
    """Keep FF++ ROI entries separate from an existing DFD cache directory.

    Cache schemas and filename keys predate multi-corpus runs. A corpus-specific
    directory prevents same-name/same-size source videos from aliasing without
    changing the portable `.npz` format or DFD cache location.
    """
    root = Path(cache_dir)
    corpus = str(clip.get("corpus", DFD_CORPUS))
    if corpus == DFD_CORPUS:
        return root
    corpus_slug = CORPUS_ID_PREFIXES.get(corpus, "other_corpus_").rstrip("_")
    method_slug = re.sub(r"[^a-z0-9]+", "_", str(clip.get("clip_tag", "original")).lower()).strip("_")
    return root / corpus_slug / (method_slug or "unknown_method")


def _prefix_corpus_clip(clip: dict, corpus: str) -> dict:
    """Namespace identities and video IDs before connected-component splitting."""
    try:
        prefix = CORPUS_ID_PREFIXES[corpus]
    except KeyError:
        raise ValueError(f"Unsupported dataset corpus: {corpus!r}") from None
    out = dict(clip)
    out["corpus"] = corpus
    out["source_id"] = f"{prefix}{clip['source_id']}"
    out["target_id"] = f"{prefix}{clip['target_id']}"
    out["match_key"] = f"{prefix}{clip.get('match_key', clip['target_id'])}"
    out["video_id"] = f"{prefix.rstrip('_')}/{clip['video_id']}"
    return out


def discover_multicorpus_dataset(
    dfd_root: str | Path | None = None,
    ffpp_root: str | Path | None = None,
) -> list[dict]:
    """Load DFD plus optional FF++ clips with globally isolated identities.

    Each supplied root must contain matched clips from its requested corpus;
    ``None`` explicitly omits that corpus. Every identity is prefixed before
    matching or graph splitting. Explicit FF++ roots cannot silently fall back
    to a DFD-only evaluation after c40/raw copies are excluded.
    """
    roots = []
    for raw_root, corpus in ((dfd_root, DFD_CORPUS), (ffpp_root, FFPP_CORPUS)):
        if raw_root is None or str(raw_root).strip() == "":
            continue
        root = Path(raw_root).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {root}")
        roots.append((root, corpus))
    if not roots:
        raise ValueError("At least one DFD or FF++ dataset root is required")

    clips = []
    seen_paths = set()
    discovered_by_root = {}
    for root, corpus in roots:
        if root not in discovered_by_root:
            discovered_by_root[root] = discover_dfd_dataset(root)
        corpus_clips = []
        for clip in discovered_by_root[root]:
            if clip["corpus"] != corpus:
                continue
            # Explicitly exclude FF++ raw/c40 copies when a full download tree
            # contains several compression levels. Flattened c23-only trees
            # without a compression directory are still supported.
            if corpus == FFPP_CORPUS:
                parts = Path(clip["video_path"]).relative_to(root).parts[:-1]
                levels = {part.lower() for part in parts if re.fullmatch(r"(?:c\d+|raw)", part.lower())}
                if levels and levels != {"c23"}:
                    continue
            corpus_clips.append(clip)

        real_keys = {
            (clip["match_key"], clip["scene"])
            for clip in corpus_clips if clip["label"] == 0
        }
        fake_keys = {
            (clip["match_key"], clip["scene"])
            for clip in corpus_clips if clip["label"] == 1
        }
        if not real_keys & fake_keys:
            quality = " c23" if corpus == FFPP_CORPUS else ""
            raise RuntimeError(
                f"No matched {corpus}{quality} real/fake clips found under: {root}. "
                "Supply originals and their same-corpus manipulated videos; "
                "FF++ raw/c40 copies and UBFC recordings are excluded."
            )
        for clip in corpus_clips:
            absolute = os.path.normcase(str(Path(clip["video_path"]).resolve()))
            if absolute in seen_paths:
                continue
            seen_paths.add(absolute)
            clips.append(_prefix_corpus_clip(clip, corpus))
    if not clips:
        raise RuntimeError("No valid DFD or FF++ clips found in the supplied roots")
    return clips


def _complete_matched_video_ids(clips: list[dict], usable_video_ids) -> set[str]:
    """Keep a selected pair only when both members have usable features.

    Combined-corpus evaluation must retain same-corpus real controls after
    decoding, tracking or window extraction failures. Selection returns one
    real/fake pair per corpus/target/scene key.
    """
    usable = set(usable_video_ids)
    labels_by_key = defaultdict(set)
    key_by_video = {}
    for clip in clips:
        vid = clip["video_id"]
        if vid not in usable:
            continue
        key = (
            clip.get("corpus", DFD_CORPUS),
            clip.get("match_key", clip["target_id"]),
            clip["scene"],
        )
        key_by_video[vid] = key
        labels_by_key[key].add(clip["label"])
    return {vid for vid, key in key_by_video.items() if labels_by_key[key] == {0, 1}}


def _build_greedy_disjoint_blocks(
    actors: list[str],
    edge_counts: dict[tuple[str, str], int],
    n_blocks: int,
    rng: random.Random,
) -> dict[str, int]:
    """Partition actors into n_blocks balanced disjoint groups maximizing internal swaps."""
    shuffled = list(actors)
    rng.shuffle(shuffled)

    block_members = [[] for _ in range(n_blocks)]
    max_block_size = math.ceil(len(actors) / n_blocks)
    actor_block = {}

    for actor in shuffled:
        eligible_blocks = [
            b_idx for b_idx in range(n_blocks) if len(block_members[b_idx]) < max_block_size
        ]
        best_block = None
        best_score = None
        for b_idx in eligible_blocks:
            internal_edges = sum(
                edge_counts.get(tuple(sorted((actor, member))), 0)
                for member in block_members[b_idx]
            )
            score = (internal_edges, -len(block_members[b_idx]), -b_idx)
            if best_score is None or score > best_score:
                best_score = score
                best_block = b_idx

        block_members[best_block].append(actor)
        actor_block[actor] = best_block

    return actor_block


def _scene_priority_score(scene: str) -> int:
    """Prefer stationary/talking scenes over away-walking or pan scenes when subsampling."""
    s = scene.lower()
    if any(tok in s for tok in ("exit", "pan", "walking_down_street", "away", "surprised")):
        return 0
    if "walking" in s:
        return 1
    if any(
        tok in s
        for tok in (
            "talking",
            "still",
            "couch",
            "speech",
            "secret",
            "meeting",
            "hugging",
            "laughing",
        )
    ):
        return 3
    return 2


def build_matched_dfd_pairs(
    clips: list[dict],
    max_pairs: int | None = 100,
    n_splits: int = 5,
    seed: int = 42,
):
    """Select balanced real/fake pairs without cross-corpus matching.

    The historical function name is retained.  New corpus-aware records are
    matched on ``(corpus, match_key, scene)``; legacy records fall back to the
    original ``(target_id, scene)`` key.
    """
    reals_by_key = {}
    fakes_by_key = defaultdict(list)

    for clip in clips:
        key = (
            clip.get("corpus", DFD_CORPUS),
            clip.get("match_key", clip["target_id"]),
            clip["scene"],
        )
        if clip["label"] == 0:
            reals_by_key.setdefault(key, clip)
        else:
            fakes_by_key[key].append(clip)

    matched_keys = sorted(set(reals_by_key) & set(fakes_by_key))
    if not matched_keys:
        raise RuntimeError(
            "No matched (target_id, scene) real/fake pairs found in dataset."
        )

    rng = random.Random(seed)
    all_pair_entries = []
    for key in matched_keys:
        real_clip = reals_by_key[key]
        all_pair_entries.append((real_clip["source_id"], real_clip["target_id"], 0))
        for fake_clip in fakes_by_key[key]:
            all_pair_entries.append((fake_clip["source_id"], fake_clip["target_id"], 1))

    natural_components, _ = _find_connected_components(all_pair_entries)

    if len(natural_components) >= n_splits:
        actor_to_comp = {
            actor: comp["component_id"]
            for comp in natural_components
            for actor in comp["identities"]
        }
        pair_candidates = []
        for key in matched_keys:
            fake_choices = sorted(fakes_by_key[key], key=lambda c: c["video_id"])
            chosen_fake = fake_choices[rng.randrange(len(fake_choices))]
            comp_id = actor_to_comp[reals_by_key[key]["target_id"]]
            pair_candidates.append((reals_by_key[key], chosen_fake, comp_id))
        strategy = "natural_components"
    else:
        # Dense DFD swaps connect actors into < n_splits global components.
        # Partition actors into B disjoint identity blocks and retain within-block pairs.
        actors = sorted(
            {
                clip["target_id"]
                for key in matched_keys
                for clip in (reals_by_key[key], *fakes_by_key[key])
            }
            | {
                fake["source_id"]
                for key in matched_keys
                for fake in fakes_by_key[key]
            }
        )
        edge_counts = defaultdict(int)
        for key in matched_keys:
            for fake in fakes_by_key[key]:
                edge_counts[tuple(sorted((fake["target_id"], fake["source_id"])))] += 1

        n_blocks = min(len(actors), max(n_splits, len(actors) // 5))
        actor_block = _build_greedy_disjoint_blocks(actors, edge_counts, n_blocks, rng)

        pair_candidates = []
        for key in matched_keys:
            real_clip = reals_by_key[key]
            t_block = actor_block[real_clip["target_id"]]
            within_block_fakes = [
                fake
                for fake in fakes_by_key[key]
                if actor_block[fake["source_id"]] == t_block
            ]
            if not within_block_fakes:
                continue
            within_block_fakes.sort(key=lambda c: c["video_id"])
            chosen_fake = within_block_fakes[rng.randrange(len(within_block_fakes))]
            pair_candidates.append((real_clip, chosen_fake, t_block))

        strategy = f"disjoint_actor_blocks({n_blocks})"

    if not pair_candidates:
        raise RuntimeError(
            "Unable to form matched real/fake pairs within identity-disjoint blocks."
        )

    # Balance sampling across blocks and prioritize frontal/stationary scenes first.
    buckets = defaultdict(list)
    for real_clip, fake_clip, block_id in pair_candidates:
        buckets[block_id].append((real_clip, fake_clip))

    for b_id in buckets:
        buckets[b_id].sort(
            key=lambda pair: (_scene_priority_score(pair[0]["scene"]), rng.random())
        )

    ordered_pairs = []
    bucket_keys = sorted(buckets)
    while any(buckets[b_id] for b_id in bucket_keys):
        for b_id in bucket_keys:
            if buckets[b_id]:
                ordered_pairs.append(buckets[b_id].pop())
                if max_pairs is not None and len(ordered_pairs) >= max_pairs:
                    break
        if max_pairs is not None and len(ordered_pairs) >= max_pairs:
            break

    selected_videos = []
    for real_clip, fake_clip in ordered_pairs:
        selected_videos.append(real_clip)
        selected_videos.append(fake_clip)

    selected_components, _ = _find_connected_components(
        [(c["source_id"], c["target_id"], c["label"]) for c in selected_videos]
    )
    if len(selected_components) < n_splits:
        raise RuntimeError(
            f"Selected subset has only {len(selected_components)} connected "
            f"components (< n_splits={n_splits}); reduce n_splits or inspect actor IDs."
        )

    stats = {
        "strategy": strategy,
        "natural_components": len(natural_components),
        "selected_components": len(selected_components),
        "num_pairs": len(ordered_pairs),
        "num_videos": len(selected_videos),
        "videos_by_corpus": {
            corpus: sum(clip.get("corpus", DFD_CORPUS) == corpus for clip in selected_videos)
            for corpus in sorted({clip.get("corpus", DFD_CORPUS) for clip in selected_videos})
        },
    }
    return selected_videos, stats


# ============================================================
# MULTI-ROI VIDEO CACHING & COHERENCE / PIVOT FEATURES
# ============================================================


def get_multi_roi_cache_path(
    video_path: str | Path,
    model_path: str | Path,
    cache_dir: str | Path = "cache/roi_signals",
    target_height: int | None = 720,
    max_seconds: float | None = 20.0,
) -> Path:
    """Compute a deterministic cache file path keyed by video filename, size, and extraction config."""
    v_path = Path(video_path)
    m_path = Path(model_path)
    v_stat = v_path.stat()
    m_stat = m_path.stat()
    raw_key = (
        f"{v_path.name}|{v_stat.st_size}|{m_stat.st_size}|"
        f"{target_height}|sec={max_seconds}|v{ROI_CACHE_VERSION}"
    )
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16]
    return Path(cache_dir) / f"{v_path.stem}_{digest}.npz"


def load_multi_roi_cache(cache_path: Path, video_size: int) -> dict | None:
    """Load a validated multi-ROI signal cache entry, or return None on miss/mismatch."""
    if not cache_path.is_file():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as cached:
            if (
                int(cached["cache_version"].item()) == ROI_CACHE_VERSION
                and int(cached["video_size"].item()) == video_size
            ):
                return {
                    "forehead": cached["forehead"].copy(),
                    "left_cheek": cached["left_cheek"].copy(),
                    "right_cheek": cached["right_cheek"].copy(),
                    "fps": float(cached["fps"].item()),
                    "num_frames": int(cached["num_frames"].item()),
                    "from_cache": True,
                }
    except Exception:
        return None
    return None


def save_multi_roi_cache(cache_path: Path, video_size: int, extracted: dict) -> None:
    """Atomically persist multi-ROI RGB signals using the shared ROI cache schema."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(f"{cache_path.stem}.tmp.npz")
    try:
        np.savez(
            tmp_path,
            cache_version=ROI_CACHE_VERSION,
            video_size=video_size,
            forehead=extracted["forehead"],
            left_cheek=extracted["left_cheek"],
            right_cheek=extracted["right_cheek"],
            fps=extracted["fps"],
            num_frames=extracted["num_frames"],
        )
        tmp_path.replace(cache_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def get_multi_roi_video_signals(
    video_path: str | Path,
    model_path: str | Path,
    cache_dir: str | Path = "cache/roi_signals",
    max_seconds: float | None = 20.0,
    target_height: int | None = 720,
) -> dict:
    """Load cached multi-ROI RGB signals or extract and atomically cache them."""
    v_path = Path(video_path)
    resolved_model = ensure_face_landmarker_model(model_path, auto_download=True)
    video_size = v_path.stat().st_size
    cache_path = get_multi_roi_cache_path(
        v_path,
        resolved_model,
        cache_dir=cache_dir,
        target_height=target_height,
        max_seconds=max_seconds,
    )

    cached = load_multi_roi_cache(cache_path, video_size)
    if cached is not None:
        return cached

    cap = cv2.VideoCapture(str(v_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video: {v_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()

    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid video FPS for {v_path}: {fps}")

    max_frames = (
        max(1, int(round(max_seconds * fps)))
        if max_seconds is not None and max_seconds > 0
        else None
    )

    extracted = extract_multi_roi_rgb_signals(
        str(v_path),
        str(model_path),
        max_frames=max_frames,
        target_height=target_height,
        auto_download=True,
    )

    save_multi_roi_cache(cache_path, video_size, extracted)

    extracted["from_cache"] = False
    return extracted


def _validate_1d_finite_signal(sig: np.ndarray, name: str) -> np.ndarray:
    """Validate and coerce a 1D non-empty finite float64 signal."""
    arr = np.asarray(sig, dtype=np.float64)
    if arr.ndim != 1 or len(arr) < 32:
        raise ValueError(f"{name} must be a 1D signal with at least 32 samples")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return arr


def _resolve_welch_params(n_samples: int, fs: float) -> tuple[int, int]:
    """Compute Welch Hann segment length ensuring >= 3 overlapping segments."""
    if not np.isfinite(fs) or fs <= 7.0:
        raise ValueError(f"Sampling frequency must be finite and > 7.0 Hz (got {fs})")
    target_sec = 3.0 if n_samples < int(round(9.0 * fs)) else 4.0
    target_nperseg = max(16, int(round(target_sec * fs)))
    # At least 2 segments with 50% overlap -> >= 3 segments when n_samples >= 2 * nperseg.
    nperseg = max(16, min(target_nperseg, n_samples // 2))
    noverlap = nperseg // 2
    return nperseg, noverlap


def compute_coherence_features(
    sig1: np.ndarray, sig2: np.ndarray, fs: float = 30.0
) -> np.ndarray:
    """Compute pairwise Welch Magnitude-Squared Coherence features.

    Uses a Hann window with 50% overlap and returns 6 features covering the
    cardiac band [0.7, 3.0] Hz and residual band [3.0, min(14.0, 0.45 * fs)] Hz:
      [cardiac_mean, cardiac_max, cardiac_csd_peak_coh,
       residual_mean, residual_max, cardiac_minus_residual]
    """
    x = _validate_1d_finite_signal(sig1, "sig1")
    y = _validate_1d_finite_signal(sig2, "sig2")
    if len(x) != len(y):
        raise ValueError("sig1 and sig2 must have equal length")

    nperseg, noverlap = _resolve_welch_params(len(x), fs)

    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.zeros(6, dtype=np.float64)

    freqs, cxy = signal.coherence(
        x,
        y,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="linear",
    )
    _, pxy = signal.csd(
        x,
        y,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="linear",
    )

    cxy = np.clip(np.nan_to_num(np.real(cxy), nan=0.0), 0.0, 1.0)
    cardiac_mask = (freqs >= CARDIAC_BAND_HZ[0]) & (freqs <= CARDIAC_BAND_HZ[1])
    residual_high = min(RESIDUAL_BAND_HIGH_HZ, 0.45 * fs)
    residual_mask = (freqs > RESIDUAL_BAND_LOW_HZ) & (freqs <= residual_high)

    if np.any(cardiac_mask):
        cardiac_cxy = cxy[cardiac_mask]
        cardiac_mean = float(np.mean(cardiac_cxy))
        cardiac_max = float(np.max(cardiac_cxy))
        csd_mag = np.abs(pxy[cardiac_mask])
        peak_idx = int(np.argmax(csd_mag))
        cardiac_csd_peak_coh = float(cardiac_cxy[peak_idx])
    else:
        cardiac_mean = 0.0
        cardiac_max = 0.0
        cardiac_csd_peak_coh = 0.0

    if np.any(residual_mask):
        residual_cxy = cxy[residual_mask]
        residual_mean = float(np.mean(residual_cxy))
        residual_max = float(np.max(residual_cxy))
    else:
        residual_mean = 0.0
        residual_max = 0.0

    return np.array(
        [
            cardiac_mean,
            cardiac_max,
            cardiac_csd_peak_coh,
            residual_mean,
            residual_max,
            cardiac_mean - residual_mean,
        ],
        dtype=np.float64,
    )


def compute_cross_roi_sync_features(
    sig1: np.ndarray, sig2: np.ndarray, fs: float = 30.0
) -> np.ndarray:
    """Compute cardiac-band phase locking (PLV) and lag-tolerant cross-correlation features."""
    x = _validate_1d_finite_signal(sig1, "sig1")
    y = _validate_1d_finite_signal(sig2, "sig2")
    if len(x) != len(y):
        raise ValueError("sig1 and sig2 must have equal length")

    std_x = float(np.std(x))
    std_y = float(np.std(y))
    if std_x < 1e-12 or std_y < 1e-12:
        return np.zeros(4, dtype=np.float64)

    phase1 = np.angle(signal.hilbert(x))
    phase2 = np.angle(signal.hilbert(y))
    plv = float(np.abs(np.mean(np.exp(1j * (phase1 - phase2)))))

    z1 = (x - np.mean(x)) / std_x
    z2 = (y - np.mean(y)) / std_y
    xc_zero = float(np.clip(np.mean(z1 * z2), -1.0, 1.0))

    max_lag = min(len(x) - 1, max(1, int(round(0.4 * fs))))
    mid = len(z1) - 1
    xc_window = signal.correlate(z1, z2, mode="full")[mid - max_lag : mid + max_lag + 1] / len(z1)
    xc_max_signed = float(np.clip(np.max(xc_window), -1.0, 1.0))
    xc_max_abs = float(np.clip(np.max(np.abs(xc_window)), 0.0, 1.0))
    return np.array([plv, xc_zero, xc_max_signed, xc_max_abs], dtype=np.float64)


def compute_spectral_pivot_features(
    sig: np.ndarray, fs: float = 30.0
) -> np.ndarray:
    """Compute multi-band 0.7-14 Hz log-PSD ratios, spectral entropy, and PAPR features."""
    x = _validate_1d_finite_signal(sig, "sig")
    nperseg, noverlap = _resolve_welch_params(len(x), fs)

    if np.std(x) < 1e-12:
        return np.zeros(7, dtype=np.float64)

    freqs, psd = signal.welch(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="linear",
    )
    psd = np.maximum(np.nan_to_num(psd, nan=0.0), 0.0)

    eps = 1e-12
    bb_hi = min(RESIDUAL_BAND_HIGH_HZ, 0.45 * fs)
    bands = ((0.7, 1.5), (1.5, 3.0), (3.0, 6.0), (6.0, bb_hi))

    total_mask = (freqs >= 0.7) & (freqs <= bb_hi)
    total_psd = psd[total_mask] if np.any(total_mask) else np.array([0.0])
    total_power = float(np.sum(total_psd)) + eps

    band_ratios = []
    for lo, hi in bands:
        b_mask = (freqs >= lo) & (freqs <= hi) if lo < hi else np.zeros_like(freqs, dtype=bool)
        b_power = float(np.sum(psd[b_mask])) if np.any(b_mask) else 0.0
        band_ratios.append(float(np.log10((b_power + eps) / total_power)))

    cardiac_mask = (freqs >= CARDIAC_BAND_HZ[0]) & (freqs <= CARDIAC_BAND_HZ[1])
    cardiac_psd = psd[cardiac_mask] if np.any(cardiac_mask) else np.array([0.0])
    cardiac_power = float(np.sum(cardiac_psd))

    if cardiac_power > eps and len(cardiac_psd) > 1:
        probs = cardiac_psd / (cardiac_power + eps)
        probs = probs[probs > 0]
        cardiac_entropy = float(-np.sum(probs * np.log(probs)) / np.log(len(cardiac_psd)))
        cardiac_papr = float(np.log1p(np.max(cardiac_psd) / (np.mean(cardiac_psd) + eps)))
    else:
        cardiac_entropy = 1.0
        cardiac_papr = 0.0

    if total_power > eps and len(total_psd) > 1:
        probs_all = total_psd / total_power
        probs_all = probs_all[probs_all > 0]
        bb_entropy = float(-np.sum(probs_all * np.log(probs_all)) / np.log(len(total_psd)))
    else:
        bb_entropy = 1.0

    return np.array(
        band_ratios + [cardiac_entropy, cardiac_papr, bb_entropy], dtype=np.float64
    )


def _clean_roi_window_rgb(
    window_rgb: np.ndarray, min_valid_fraction: float = 0.75
) -> np.ndarray | None:
    """Interpolate occasional NaNs in an RGB window if coverage >= min_valid_fraction."""
    if window_rgb.ndim != 2 or window_rgb.shape[1] != 3 or len(window_rgb) == 0:
        return None

    valid_mask = np.all(np.isfinite(window_rgb), axis=1)
    if float(np.mean(valid_mask)) < min_valid_fraction or np.sum(valid_mask) < 2:
        return None

    cleaned = window_rgb.astype(np.float64, copy=True)
    if not np.all(valid_mask):
        idx = np.arange(len(cleaned))
        for ch in range(3):
            cleaned[~valid_mask, ch] = np.interp(
                idx[~valid_mask], idx[valid_mask], cleaned[valid_mask, ch]
            )

    if np.any(np.mean(cleaned, axis=0) <= 1e-6):
        return None

    return cleaned


def _build_window_starts(n_frames: int, win_samples: int, step_samples: int) -> tuple[list[int], int]:
    """Return sliding window start offsets and resolved window length."""
    if n_frames < win_samples:
        return [0], n_frames
    starts = list(range(0, n_frames - win_samples + 1, step_samples))
    last_start = n_frames - win_samples
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts, win_samples


def _compute_single_window_feature_rows(
    cleaned_rois: dict[str, np.ndarray], fps: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute CHROM coherence + PLV sync and multi-band spectral pivot features."""
    broadband_high_hz = min(RESIDUAL_BAND_HIGH_HZ, 0.45 * fps)
    cardiac_pulses = {}
    broadband_pulses = {}
    try:
        for name in ROI_NAMES:
            cardiac_pulses[name] = extract_chrom(
                cleaned_rois[name],
                fs=fps,
                win_sec=1.6,
                low_hz=CARDIAC_BAND_HZ[0],
                high_hz=CARDIAC_BAND_HZ[1],
                filter_chrom_components=True,
            )
            broadband_pulses[name] = extract_chrom(
                cleaned_rois[name],
                fs=fps,
                win_sec=1.6,
                low_hz=CARDIAC_BAND_HZ[0],
                high_hz=broadband_high_hz,
                filter_chrom_components=False,
            )
    except ValueError:
        return None

    coh_feats = np.concatenate(
        [
            compute_coherence_features(
                broadband_pulses[r1], broadband_pulses[r2], fs=fps
            )
            for r1, r2 in ROI_PAIRS
        ]
    )
    sync_feats = np.concatenate(
        [
            compute_cross_roi_sync_features(
                cardiac_pulses[r1], cardiac_pulses[r2], fs=fps
            )
            for r1, r2 in ROI_PAIRS
        ]
    )
    piv_feats = np.concatenate(
        [compute_spectral_pivot_features(broadband_pulses[r], fs=fps) for r in ROI_NAMES]
    )

    coh_sync = np.concatenate([coh_feats, sync_feats])
    if not (np.all(np.isfinite(coh_sync)) and np.all(np.isfinite(piv_feats))):
        return None
    return coh_sync, piv_feats


def _scan_windows_for_features(
    roi_signals: dict,
    starts: list[int],
    win_len: int,
    fps: float,
    min_valid_fraction: float,
):
    """Evaluate candidate window intervals and keep valid multi-ROI feature vectors."""
    coherence_rows = []
    pivot_rows = []
    for start in starts:
        end = start + win_len
        cleaned_rois = {}
        ok = True
        for name in ROI_NAMES:
            cleaned = _clean_roi_window_rgb(
                roi_signals[name][start:end],
                min_valid_fraction=min_valid_fraction,
            )
            if cleaned is None:
                ok = False
                break
            cleaned_rois[name] = cleaned

        if not ok:
            continue

        row_pair = _compute_single_window_feature_rows(cleaned_rois, fps)
        if row_pair is not None:
            coherence_rows.append(row_pair[0])
            pivot_rows.append(row_pair[1])

    return coherence_rows, pivot_rows


def extract_video_window_features(
    roi_signals: dict,
    window_sec: float = 10.0,
    step_sec: float = 5.0,
    min_valid_fraction: float = 0.65,
):
    """Slice one video's multi-ROI traces into windows and extract coherence + pivot features."""
    fps = float(roi_signals["fps"])
    if not np.isfinite(fps) or fps <= 7.0:
        raise ValueError(f"Unsupported sampling rate for M2 coherence features: {fps}")

    n_frames = min(len(roi_signals[name]) for name in ROI_NAMES)
    min_clip_frames = max(64, int(round(4.0 * fps)))
    n_coh_sync = len(COHERENCE_FEATURE_NAMES) + len(SYNC_FEATURE_NAMES)
    if n_frames < min_clip_frames:
        return (
            np.empty((0, n_coh_sync), dtype=np.float64),
            np.empty((0, len(PIVOT_FEATURE_NAMES)), dtype=np.float64),
        )

    win_samples = max(int(round(window_sec * fps)), int(round(6.0 * fps)))
    step_samples = max(1, int(round(step_sec * fps)))
    starts, win_len = _build_window_starts(n_frames, win_samples, step_samples)

    coherence_rows, pivot_rows = _scan_windows_for_features(
        roi_signals, starts, win_len, fps, min_valid_fraction
    )

    # Fallback scan at 1.0s stride over 6s windows if coarse stride missed an isolated frontal segment.
    if not coherence_rows:
        fallback_win = min(n_frames, max(min_clip_frames, int(round(6.0 * fps))))
        fine_step = max(1, int(round(1.0 * fps)))
        fine_starts, fine_len = _build_window_starts(n_frames, fallback_win, fine_step)
        coherence_rows, pivot_rows = _scan_windows_for_features(
            roi_signals, fine_starts, fine_len, fps, min_valid_fraction
        )

    if not coherence_rows:
        return (
            np.empty((0, n_coh_sync), dtype=np.float64),
            np.empty((0, len(PIVOT_FEATURE_NAMES)), dtype=np.float64),
        )

    return np.vstack(coherence_rows), np.vstack(pivot_rows)


# ============================================================
# CLASSIFIER TRAINING, VIDEO-LEVEL VOTING & GATE CHECK
# ============================================================


def _build_classifier_pipeline(
    model_type: str,
    seed: int,
    *,
    y_train: np.ndarray | None = None,
) -> Pipeline:
    """Create a scaled classifier with sigmoid-calibrated SVM probabilities.

    Calibration uses three folds, or two when the training minority count is two.
    A single minority sample cannot support held-out calibration, so use the
    existing regularized logistic model for that training fold instead.
    """
    kind = model_type.lower().strip()
    if kind in ("logreg", "logistic_regression"):
        clf = LogisticRegression(
            C=0.2,
            max_iter=2000,
            class_weight="balanced",
            random_state=seed,
        )
    elif kind in ("svm", "svm_rbf", "rbf_svm", "svm_linear", "linear_svm"):
        cv = 3
        if y_train is not None:
            _, counts = np.unique(y_train, return_counts=True)
            if len(counts) != 2:
                raise ValueError("SVM calibration requires two training classes")
            cv = min(cv, int(counts.min()))
        if cv < 2:
            return _build_classifier_pipeline("logreg", seed)

        svc = SVC(
            C=1.0,
            kernel="linear" if kind in ("svm_linear", "linear_svm") else "rbf",
            class_weight="balanced",
            random_state=seed,
        )
        calibration_parameters = signature(CalibratedClassifierCV).parameters
        estimator_argument = "estimator" if "estimator" in calibration_parameters else "base_estimator"
        calibration_options = {estimator_argument: svc, "cv": cv, "method": "sigmoid"}
        if "ensemble" in calibration_parameters:
            calibration_options["ensemble"] = False
        clf = CalibratedClassifierCV(**calibration_options)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def _detector_weight_arrays(weights: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Validate a portable binary DFD model, including its exact feature ordering."""
    try:
        if weights["schema_version"] != DETECTOR_WEIGHTS_SCHEMA:
            raise ValueError("Unsupported detector weights schema")
        if weights["feature_names"] != list(DETECTOR_FEATURE_NAMES):
            raise ValueError("Detector weights must use the ordered 51 DFD feature names")
        if weights["classes"] != [0, 1]:
            raise ValueError("Detector classes must be [0, 1] (real, fake)")
        mean = np.asarray(weights["scaler"]["mean"], dtype=np.float64)
        scale = np.asarray(weights["scaler"]["scale"], dtype=np.float64)
        coef = np.asarray(weights["classifier"]["coef"], dtype=np.float64)
        intercept = float(weights["classifier"]["intercept"])
    except (KeyError, TypeError) as exc:
        raise ValueError("Invalid portable detector weights") from exc
    for name, values in (("mean", mean), ("scale", scale), ("coef", coef)):
        if values.shape != (len(DETECTOR_FEATURE_NAMES),) or not np.all(np.isfinite(values)):
            raise ValueError(f"Detector {name} must contain 51 finite values")
    if np.any(scale <= 0) or not np.isfinite(intercept):
        raise ValueError("Detector scales must be positive and intercept finite")
    return mean, scale, coef, intercept


def load_detector_weights(path: str | Path) -> dict:
    """Read and validate JSON weights without loading pickles or sklearn objects."""
    weights = json.loads(Path(path).read_text(encoding="utf-8"))
    _detector_weight_arrays(weights)
    return weights


def save_detector_weights(
    pipeline: Pipeline,
    out_path: str | Path,
    *,
    training_metadata: dict | None = None,
) -> dict:
    """Export a fitted StandardScaler + binary LogisticRegression on 51 DFD features."""
    if not isinstance(pipeline, Pipeline) or len(pipeline.steps) != 2:
        raise ValueError("Expected a StandardScaler + LogisticRegression pipeline")
    scaler, classifier = (step for _, step in pipeline.steps)
    if not isinstance(scaler, StandardScaler) or not isinstance(classifier, LogisticRegression):
        raise ValueError("Only StandardScaler + LogisticRegression can be exported")
    if not scaler.with_mean or not scaler.with_std:
        raise ValueError("Detector scaler must center and scale its features")
    if (
        not hasattr(classifier, "coef_")
        or classifier.coef_.shape != (1, len(DETECTOR_FEATURE_NAMES))
        or not np.array_equal(classifier.classes_, [0, 1])
        or not hasattr(scaler, "mean_")
    ):
        raise ValueError("Expected a fitted binary detector with 51 features and classes [0, 1]")
    weights = {
        "schema_version": DETECTOR_WEIGHTS_SCHEMA,
        "model": "dfd_logreg_51",
        "feature_names": list(DETECTOR_FEATURE_NAMES),
        "classes": [0, 1],
        "scaler": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()},
        "classifier": {
            "coef": classifier.coef_[0].tolist(),
            "intercept": float(classifier.intercept_[0]),
        },
    }
    if training_metadata is not None:
        weights["training"] = training_metadata
    _detector_weight_arrays(weights)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        tmp_path.write_text(json.dumps(weights, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return weights


def score_detector_weights(X_51: np.ndarray, weights: dict) -> np.ndarray:
    """Return P(fake) per row, matching ``pipeline.predict_proba(X)[:, 1]``."""
    mean, scale, coef, intercept = _detector_weight_arrays(weights)
    features = np.asarray(X_51, dtype=np.float64)
    if features.ndim == 1:
        features = features.reshape(1, -1)
    if features.ndim != 2 or features.shape[1] != len(DETECTOR_FEATURE_NAMES):
        raise ValueError("X_51 must have exactly 51 ordered feature columns")
    if not np.all(np.isfinite(features)):
        raise ValueError("X_51 contains NaN or infinite values")
    return expit(((features - mean) / scale) @ coef + intercept)


def export_detector_from_roi_cache(
    cache_dir: str | Path,
    out_path: str | Path,
    *,
    window_sec: float = 10.0,
    step_sec: float = 5.0,
    n_splits: int = 5,
    seed: int = 42,
) -> dict:
    """Fit a presentation model from matched DFD v2 ROI caches, without raw videos.

    Identity-disjoint CV is run before fitting the final presentation pipeline on
    the selected traces. Its scores on those training clips are not OOF results.
    UBFC and attacked-cache filenames are excluded by the DFD filename parser.
    """
    clips, signals_by_id = [], {}
    for path in sorted(Path(cache_dir).glob("*.npz")):
        match = re.fullmatch(r"(.+)_([0-9a-f]{16})", path.stem)
        if match is None:
            continue
        stem = match.group(1)
        if DFD_MANIPULATED_RE.fullmatch(stem):
            folder = "DFD_manipulated_sequences"
        elif DFD_ORIGINAL_RE.fullmatch(stem):
            folder = "DFD_original sequences"
        else:
            continue
        # Attacked outputs carry a suffix after their hash instead of ending in it.
        if re.search(r"_variant_[a-d]$", stem):
            continue
        meta = parse_video_identity_metadata(Path(folder) / f"{stem}.mp4")
        with np.load(path, allow_pickle=False) as cached:
            if int(cached["cache_version"].item()) != ROI_CACHE_VERSION:
                continue
            video_size = int(cached["video_size"].item())
        rois = load_multi_roi_cache(path, video_size)
        if rois is None:
            raise ValueError(f"Invalid v{ROI_CACHE_VERSION} ROI cache: {path.name}")
        if meta["video_id"] in signals_by_id:
            previous = signals_by_id[meta["video_id"]]
            if previous["fps"] == rois["fps"] and all(
                np.array_equal(previous[roi], rois[roi], equal_nan=True) for roi in ROI_NAMES
            ):
                continue
            raise ValueError(f"Multiple cache configurations for {stem}; use one clean M2 cache folder")
        clips.append(meta)
        signals_by_id[meta["video_id"]] = rois

    selected, subset_stats = build_matched_dfd_pairs(
        clips, max_pairs=None, n_splits=n_splits, seed=seed
    )
    rows, labels, pairs, video_ids = [], [], [], []
    for clip in selected:
        coh, pivot = extract_video_window_features(
            signals_by_id[clip["video_id"]], window_sec=window_sec, step_sec=step_sec
        )
        if len(coh) == 0:
            continue
        rows.append(np.hstack([coh, pivot]))
        labels.extend([clip["label"]] * len(coh))
        pairs.extend([clip] * len(coh))
        video_ids.extend([clip["video_id"]] * len(coh))
    if not rows:
        raise ValueError("No valid matched DFD feature windows in the ROI cache")
    X, y = np.vstack(rows), np.asarray(labels, dtype=np.int64)
    evaluation = train_and_evaluate_detector(
        X, y, pairs, video_ids=video_ids, n_splits=n_splits, seed=seed, model_type="logreg"
    )
    pipeline = _build_classifier_pipeline("logreg", seed)
    pipeline.fit(X, y)
    weights = save_detector_weights(pipeline, out_path, training_metadata={
        "corpus": "DFD",
        "fit": "all selected cached windows (presentation model, not OOF)",
        "num_videos": evaluation["num_videos"],
        "num_windows": len(X),
        "window_sec": window_sec,
        "step_sec": step_sec,
        "seed": seed,
        "n_splits": n_splits,
        "identity_disjoint_cv_video_roc_auc": evaluation["video_roc_auc"],
        "benchmark_decision_threshold": 0.50,
        "benchmark_roc_auc_gate": ROC_AUC_GATE,
        "ui_decision_threshold": 0.65,
    })
    return {
        "weights": weights,
        "num_videos": evaluation["num_videos"],
        "num_windows": len(X),
        "video_roc_auc": evaluation["video_roc_auc"],
        "subset_stats": subset_stats,
    }


def _aggregate_video_predictions(
    video_ids: list,
    y_true: np.ndarray,
    probs: np.ndarray,
    votes: np.ndarray,
) -> list[dict]:
    """Aggregate window-level probabilities and binary votes to unique video predictions."""
    grouped = defaultdict(list)
    for idx, vid in enumerate(video_ids):
        grouped[vid].append(idx)

    results = []
    for vid, indices in grouped.items():
        idx_arr = np.asarray(indices, dtype=np.int64)
        true_labels = y_true[idx_arr]
        if len(np.unique(true_labels)) != 1:
            raise ValueError(f"Inconsistent ground-truth labels inside video_id={vid}")

        mean_prob = float(np.mean(probs[idx_arr]))
        vote_frac = float(np.mean(votes[idx_arr]))
        if vote_frac > 0.5:
            maj_pred = 1
        elif vote_frac < 0.5:
            maj_pred = 0
        else:
            maj_pred = 1 if mean_prob >= 0.5 else 0

        results.append(
            {
                "video_id": str(vid),
                "true_label": int(true_labels[0]),
                "pred_label": int(maj_pred),
                "mean_prob": mean_prob,
                "vote_fraction": vote_frac,
                "num_windows": int(len(idx_arr)),
                "is_true_positive_fake": bool(true_labels[0] == 1 and maj_pred == 1),
            }
        )

    return results


def train_and_evaluate_detector(
    X: np.ndarray,
    y: np.ndarray,
    pairs: list,
    video_ids: list | None = None,
    n_splits: int = 5,
    seed: int = 42,
    model_type: str = "logreg",
) -> dict:
    """Train classifier on connected-identity splits and evaluate video-level ROC-AUC."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)

    if X_arr.ndim != 2 or X_arr.shape[0] == 0:
        raise ValueError("X must be a non-empty 2D feature matrix")
    if y_arr.ndim != 1 or len(y_arr) != X_arr.shape[0]:
        raise ValueError("y must be a 1D label array aligned with X")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X contains NaN or infinite values")
    if set(np.unique(y_arr)) - {0, 1}:
        raise ValueError("y must contain binary labels {0, 1}")
    if len(pairs) != X_arr.shape[0]:
        raise ValueError("pairs length must match number of rows in X")

    resolved_video_ids = (
        [f"sample_{i}" for i in range(len(y_arr))]
        if video_ids is None
        else [str(v) for v in video_ids]
    )
    if len(resolved_video_ids) != len(y_arr):
        raise ValueError("video_ids length must match X")

    folds = split_by_connected_identities(pairs, n_splits=n_splits, seed=seed)

    oof_probs = np.full(len(y_arr), np.nan, dtype=np.float64)
    oof_votes = np.full(len(y_arr), -1, dtype=np.int64)
    fold_aucs = []
    fold_classifiers = []

    for fold_num, (train_idx, test_idx) in enumerate(folds):
        y_train = y_arr[train_idx]
        if len(np.unique(y_train)) < 2:
            raise ValueError(
                f"Training fold {fold_num} contains only one class; cannot fit binary classifier."
            )

        pipeline = _build_classifier_pipeline(model_type, seed=seed + fold_num, y_train=y_train)
        pipeline.fit(X_arr[train_idx], y_train)

        classifier = pipeline.named_steps["clf"]
        uses_calibration = isinstance(classifier, CalibratedClassifierCV)
        fold_classifiers.append({
            "fold": fold_num,
            "classifier": "calibrated_svc" if uses_calibration else "logreg",
            "calibration_method": "sigmoid" if uses_calibration else None,
            "calibration_cv": classifier.cv if uses_calibration else None,
            "fallback_reason": (
                "Only one minority-class training sample; held-out SVM calibration is unavailable."
                if not uses_calibration and model_type.lower().strip() not in ("logreg", "logistic_regression")
                else None
            ),
        })

        test_probs = pipeline.predict_proba(X_arr[test_idx])[:, 1]
        test_votes = (test_probs >= 0.5).astype(np.int64)

        oof_probs[test_idx] = test_probs
        oof_votes[test_idx] = test_votes

        fold_videos = _aggregate_video_predictions(
            [resolved_video_ids[i] for i in test_idx],
            y_arr[test_idx],
            test_probs,
            test_votes,
        )
        fv_true = np.array([v["true_label"] for v in fold_videos])
        fv_score = np.array([v["mean_prob"] for v in fold_videos])
        if len(np.unique(fv_true)) == 2:
            fold_aucs.append(float(roc_auc_score(fv_true, fv_score)))

    if np.any(~np.isfinite(oof_probs)):
        raise RuntimeError("Out-of-fold predictions did not cover all samples")

    video_predictions = _aggregate_video_predictions(
        resolved_video_ids, y_arr, oof_probs, oof_votes
    )
    vy_true = np.array([v["true_label"] for v in video_predictions], dtype=np.int64)
    vy_pred = np.array([v["pred_label"] for v in video_predictions], dtype=np.int64)
    vy_score = np.array([v["mean_prob"] for v in video_predictions], dtype=np.float64)

    window_roc_auc = float(roc_auc_score(y_arr, oof_probs))
    video_roc_auc = float(roc_auc_score(vy_true, vy_score))

    cm = confusion_matrix(vy_true, vy_pred, labels=[0, 1]).tolist()
    true_positive_fakes = sorted(
        (v for v in video_predictions if v["is_true_positive_fake"]),
        key=lambda item: item["mean_prob"],
        reverse=True,
    )

    return {
        "model_type": model_type,
        "num_windows": int(len(y_arr)),
        "num_videos": int(len(video_predictions)),
        "window_roc_auc": window_roc_auc,
        "video_roc_auc": video_roc_auc,
        "fold_video_roc_aucs": fold_aucs,
        "fold_classifiers": fold_classifiers,
        "fold_video_roc_auc_mean": float(np.mean(fold_aucs)) if fold_aucs else np.nan,
        "fold_video_roc_auc_std": float(np.std(fold_aucs)) if fold_aucs else np.nan,
        "video_accuracy": float(accuracy_score(vy_true, vy_pred)),
        "video_precision": float(precision_score(vy_true, vy_pred, zero_division=0)),
        "video_recall": float(recall_score(vy_true, vy_pred, zero_division=0)),
        "video_f1": float(f1_score(vy_true, vy_pred, zero_division=0)),
        "confusion_matrix": cm,
        "gate_passed": bool(video_roc_auc >= ROC_AUC_GATE),
        "video_predictions": video_predictions,
        "true_positive_fakes": true_positive_fakes,
    }


# ============================================================
# END-TO-END DEEPFAKE DETECTOR RUNNER
# ============================================================


def run_deepfake_detector(
    dataset_root: str = "data/faceforensics_c23",
    model_path: str = "models/face_landmarker.task",
    cache_dir: str = "cache/roi_signals",
    results_path: str = "cache/detector_results.json",
    max_pairs: int | None = 100,
    max_seconds: float | None = 20.0,
    window_sec: float = 10.0,
    step_sec: float = 5.0,
    n_splits: int = 5,
    target_height: int | None = 720,
    seed: int = 42,
    ffpp_dataset_root: str | Path | None = None,
) -> dict:
    """Run the detector on DFD, or DFD plus an optional FF++ c23 corpus."""
    print("Running Deepfake Detector evaluation...")
    clips = (
        discover_multicorpus_dataset(dataset_root, ffpp_dataset_root)
        if ffpp_dataset_root
        else discover_dfd_dataset(dataset_root)
    )
    selected_videos, subset_stats = build_matched_dfd_pairs(
        clips, max_pairs=max_pairs, n_splits=n_splits, seed=seed
    )
    print(
        f"Selected {subset_stats['num_videos']} matched videos "
        f"({subset_stats['num_pairs']} pairs) via {subset_stats['strategy']} "
        f"-> {subset_stats['selected_components']} identity components"
    )

    X_coh_list, X_piv_list = [], []
    y_list, pair_list, video_id_list = [], [], []
    video_path_map = {}
    skipped_videos = []
    features_by_video = {}

    total_videos = len(selected_videos)
    for idx, clip in enumerate(selected_videos, start=1):
        try:
            rois = get_multi_roi_video_signals(
                clip["video_path"],
                model_path,
                cache_dir=roi_cache_dir_for_clip(cache_dir, clip),
                max_seconds=max_seconds,
                target_height=target_height,
            )
            x_coh, x_piv = extract_video_window_features(
                rois, window_sec=window_sec, step_sec=step_sec
            )
        except Exception as exc:
            skipped_videos.append({"video_id": clip["video_id"], "reason": str(exc)})
            print(f"  [{idx}/{total_videos}] Skipped {clip['video_id']}: {exc}")
            continue

        if len(x_coh) == 0:
            skipped_videos.append(
                {"video_id": clip["video_id"], "reason": "no valid multi-ROI windows"}
            )
            print(f"  [{idx}/{total_videos}] Skipped {clip['video_id']}: 0 valid windows")
            continue

        features_by_video[clip["video_id"]] = (x_coh, x_piv)

        if idx % 10 == 0 or idx == total_videos:
            tag = "cache" if rois.get("from_cache") else "extracted"
            print(
                f"  [{idx}/{total_videos}] {clip['video_id']} "
                f"({tag}, {len(x_coh)} windows)"
            )

    usable_ids = (
        _complete_matched_video_ids(selected_videos, features_by_video)
        if ffpp_dataset_root else set(features_by_video)
    )
    for clip in selected_videos:
        vid = clip["video_id"]
        if vid not in features_by_video:
            continue
        if vid not in usable_ids:
            skipped_videos.append({"video_id": vid, "reason": "matched partner has no usable multi-ROI windows"})
            continue
        x_coh, x_piv = features_by_video[vid]
        n_win = len(x_coh)
        X_coh_list.append(x_coh)
        X_piv_list.append(x_piv)
        y_list.append(np.full(n_win, clip["label"], dtype=np.int64))
        pair_meta = {
            "source_id": clip["source_id"],
            "target_id": clip["target_id"],
            "label": clip["label"],
        }
        pair_list.extend([pair_meta] * n_win)
        video_id_list.extend([clip["video_id"]] * n_win)
        video_path_map[clip["video_id"]] = clip["video_path"]

    if not X_coh_list:
        raise RuntimeError("No usable multi-ROI windows extracted from dataset.")

    X_coh_sync = np.vstack(X_coh_list)
    X_coh_only = X_coh_sync[:, : len(COHERENCE_FEATURE_NAMES)]
    X_comb = np.hstack([X_coh_sync, np.vstack(X_piv_list)])
    y_all = np.concatenate(y_list)

    remaining_components, _ = _find_connected_components(
        [_extract_pair_fields(p, i) for i, p in enumerate(pair_list)]
    )
    if len(remaining_components) < 2:
        raise RuntimeError(
            f"Only {len(remaining_components)} usable connected identity component(s) "
            "remained after video extraction; need at least 2 for CV."
        )
    effective_n_splits = min(n_splits, len(remaining_components))
    if effective_n_splits < n_splits:
        print(
            f"Warning: {len(remaining_components)} usable components remained; "
            f"adjusting CV folds from {n_splits} to {effective_n_splits}."
        )

    evaluations = {}
    feature_stages = (
        ("coherence", "Coherence", X_coh_only),
        ("coherence_sync", "Coherence+PLV", X_coh_sync),
        ("coherence_plus_pivot", "Coherence+PLV+MultiBandPivot", X_comb),
    )
    for stage_key, stage_label, X_mat in feature_stages:
        if stage_key == "coherence_plus_pivot" and not any(
            res["gate_passed"] for res in evaluations.values()
        ):
            print(
                f"\nBaseline below ROC-AUC {ROC_AUC_GATE}; running multi-band 0.7-14 Hz "
                "pivot expansion (log-PSD ratios, spectral entropy, PAPR)..."
            )
        for model_type in ("logreg", "svm_rbf"):
            res = train_and_evaluate_detector(
                X_mat,
                y_all,
                pair_list,
                video_ids=video_id_list,
                n_splits=effective_n_splits,
                seed=seed,
                model_type=model_type,
            )
            evaluations[f"{stage_key}_{model_type}"] = res
            print(
                f"[{stage_label} | {model_type}] Video ROC-AUC={res['video_roc_auc']:.4f} "
                f"(Fold mean={res['fold_video_roc_auc_mean']:.4f} +/- "
                f"{res['fold_video_roc_auc_std']:.4f}) | Acc={res['video_accuracy']:.4f} | "
                f"Gate({ROC_AUC_GATE}): {'PASS' if res['gate_passed'] else 'FAIL'}"
            )

    best_key = max(evaluations, key=lambda k: evaluations[k]["video_roc_auc"])
    best_res = evaluations[best_key]

    tp_fakes_with_paths = [
        {**item, "video_path": video_path_map.get(item["video_id"], item["video_id"])}
        for item in best_res["true_positive_fakes"]
    ]

    summary = {
        "subset_stats": subset_stats,
        "usable_subset_stats": {
            "num_videos": len(usable_ids),
            "num_identity_components": len(remaining_components),
            "videos_by_corpus": {
                corpus: sum(
                    clip["video_id"] in usable_ids
                    and clip.get("corpus", DFD_CORPUS) == corpus
                    for clip in selected_videos
                )
                for corpus in subset_stats["videos_by_corpus"]
            },
        },
        "skipped_videos": skipped_videos,
        "best_model": best_key,
        "best_video_roc_auc": best_res["video_roc_auc"],
        "gate_passed": best_res["gate_passed"],
        "models": {
            k: {
                key: val
                for key, val in res.items()
                if key not in ("video_predictions", "true_positive_fakes")
            }
            for k, res in evaluations.items()
        },
        "true_positive_fakes": tp_fakes_with_paths,
    }

    if results_path:
        out_path = Path(results_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved Deepfake Detector results to {out_path}")

    return summary


if __name__ == "__main__":
    run_deepfake_detector()
