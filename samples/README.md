# CardioBreak Sample Clips

Small, ready-to-play clips included so a fresh clone can try CardioBreak without downloading any dataset.

## Matched real / fake pairs (DFD, 1920×1080, 24 fps)

Each fake is matched to the real video of its target actor in the same scene. Fake filenames follow `<source>_<target>__<scene>__<id>.mp4`.

| Scene | Real clip (`samples/real/`) | Fake clip (`samples/fake/`) | Pair size |
|---|---|---|---|
| `kitchen_still` | `16__kitchen_still.mp4` (5.2 MB, 34 s) | `16_28__kitchen_still__U757192N.mp4` (5.0 MB, 33 s) | 10.2 MB |
| `secret_conversation` | `24__secret_conversation.mp4` (3.3 MB, 22 s) | `19_24__secret_conversation__DL7X7M6I.mp4` (1.2 MB, 7 s) | 4.4 MB |
| `talking_against_wall` | `01__talking_against_wall.mp4` (3.3 MB, 36 s) | `09_01__talking_against_wall__O8HNNX43.mp4` (3.8 MB, 41 s) | 7.2 MB |
| `kitchen_still` | `10__kitchen_still.mp4` (5.8 MB, 37 s) | `22_10__kitchen_still__J2HR5HKH.mp4` (4.9 MB, 34 s) | 10.6 MB |

## Attacked previews (Variants A–D)

`samples/attacked/variant_a.mp4`, `variant_b.mp4`, `variant_c.mp4`, `variant_d.mp4` — 1.7 MB each, 1280×720, 24 fps, 15 s.

These are viewing copies of the `16_28__kitchen_still__U757192N` fake with the Variant A (sine), B (HRV drift), C (per-patch jitter), and D (arterial harmonic + breathing) pulse injections.

Total sample folder: **~39 MB** (8 real/fake clips + 4 attacked previews).

## Use them

```powershell
# Play the four attacked previews in the OpenCV viewer (p / n to switch clips)
python webcam_demo.py --video samples/attacked --method pos

# Compare the unmodified fake with its Variant B attacked copy
python webcam_demo.py --video samples/fake/16_28__kitchen_still__U757192N.mp4 samples/attacked/variant_b.mp4 --method pos

# Play all fake clips in a row
python webcam_demo.py --video samples/fake --method pos

# Web console: upload any of these files in Acts 1-4
make ui
```

Only the `attacked/` previews are H.264-compressed viewing copies of the 15 s injection window. The research attack itself uses **lossless FFV1** clips (~261 MB each, too large for Git) because H.264 compression destroys the pulse clue; do not use the preview MP4s to reproduce the reported attack numbers. The real/fake pairs are the original compressed MP4s from the DFD dataset and can be used for viewer/console testing, but they are not the lossless FFV1 attack outputs.

## Source and terms

The DFD clips are research data derived from the Google DeepFakeDetection / FaceForensics++ corpus. They are included here only as small demo samples. Obtain the full datasets from the official sources:

- FaceForensics++ / DFD: <https://github.com/ondyari/FaceForensics> (fill in the dataset access request form linked in `dataset/README.md`)
- UBFC-rPPG: <https://sites.google.com/view/ybenezeth/ubfcrppg>

If you use CardioBreak in research, cite the original dataset papers and follow each dataset's terms of use.
