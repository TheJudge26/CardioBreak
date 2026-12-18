# UBFC-rPPG Dataset Directory

Place local UBFC-rPPG recordings here. Download the dataset from the official source: <https://sites.google.com/view/ybenezeth/ubfcrppg> (see top-level [README.md](../../README.md#datasets--sources)).

### Supported Layouts

**DATASET_1 (e.g. `5-gt`, `6-gt`, `after-exercise`):**
```text
ubfc_rppg/
└── 6-gt/
    ├── vid.avi
    └── gtdump.xmp   (or gtdump.txt)
```

**DATASET_2 (e.g. `subject1`, `subject2`):**
```text
ubfc_rppg/
└── subject1/
    ├── vid.avi
    └── ground_truth.txt
```

Run `make ubfc` (uses `forensics_benchmark.evaluate_ubfc_dataset`) or `rppg_core.evaluate_ubfc_clip`.
