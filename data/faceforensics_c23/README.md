# Deepfake Dataset Directory (DFD / FaceForensics++ c23)

This directory is the default local dataset path (`data/faceforensics_c23`), or you can stream the prepared Google Drive dataset via `G:/My Drive/CardioBreak_Data/dfd_dataset` (see top-level [README.md](../../README.md)).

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
