# Deepfake Dataset Directory (DFD / FaceForensics++ c23)

This directory is the default local dataset path (`data/faceforensics_c23`), or place the downloaded dataset bundle under `data/step42` / any folder passed as `DRIVE_DATA` (see top-level [README.md](../../README.md#datasets--sources)). Download FaceForensics++ / DFD from the official source: <https://github.com/ondyari/FaceForensics> (follow the request form linked in `dataset/README.md`).

### Supported Folder Layouts

**Option 1 — Google DeepFakeDetection (`dfd_dataset`, matched `(target_id, scene)` pairs):**
```text
dfd_dataset/
├── DFD_original sequences/
│   └── 06__kitchen_still.mp4
└── DFD_manipulated_sequences/
    └── DFD_manipulated_sequences/
        └── 06_15__kitchen_still__QRCD27P8.mp4
```

**Option 2 — FaceForensics++ c23:**
```text
data/faceforensics_c23/
├── original_sequences/
│   └── youtube/c23/videos/000.mp4
└── manipulated_sequences/
    └── <Method>/c23/videos/000_003.mp4
```

### Dual-Identity Connected-Component Splitting
Every manipulated video connects a `source_id` and a `target_id`. To prevent identity leakage across folds, `deepfake_detector.split_by_connected_identities` groups entire connected actor components into train or test folds. UBFC-rPPG is never mixed into deepfake detection to avoid dataset-shift confounds.

For combined evaluation, pass both roots to
`deepfake_detector.discover_multicorpus_dataset(dfd_root, ffpp_root)` or use
`make benchmark FFPP_DATASET="<FF++ c23 root>"` with the DFD dataset available under `DRIVE_DATA` (default `data/step42`).
`003_017.mp4` is matched to the original target sequence `003.mp4` within FF++;
DFD retains its target/scene matching. Corpus prefixes (`dfd_`, `ffpp_`) are
applied before graph splitting, and mixed raw/c40 copies are excluded.

The combined benchmark requires at least 20 usable connected components by
default and records the actual component/corpus counts after extraction. FF++
filenames provide sequence IDs; repeated-person identity annotations are needed
to establish person-level disjointness across sequences.
