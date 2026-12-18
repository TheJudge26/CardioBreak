# CardioBreak Sample Clips

Small, ready-to-play clips included so a fresh clone can try CardioBreak without downloading any dataset.

| Folder / file | What it is | Size |
|---|---|---|
| `real/16__kitchen_still.mp4` | Original (real) DFD clip, 1920×1080, 24 fps, ~34 s | 5.2 MB |
| `fake/16_28__kitchen_still__U757192N.mp4` | Deepfake from the same scene (matched real/fake pair) | 5.0 MB |
| `attacked/variant_a.mp4` | Fake clip with the Variant A (sine) pulse injection, preview copy, 1280×720, 15 s | 1.7 MB |
| `attacked/variant_b.mp4` | Same clip, Variant B (HRV drift), preview copy | 1.7 MB |
| `attacked/variant_c.mp4` | Same clip, Variant C (per-patch jitter), preview copy | 1.7 MB |
| `attacked/variant_d.mp4` | Same clip, Variant D (arterial harmonic + breathing), preview copy | 1.7 MB |

Total: ~16.8 MB.

## Use them

```powershell
# Play the four attacked previews in the OpenCV viewer (p / n to switch clips)
python webcam_demo.py --video samples/attacked --method pos

# Compare the unmodified fake with its Variant B attacked copy
python webcam_demo.py --video samples/fake/16_28__kitchen_still__U757192N.mp4 samples/attacked/variant_b.mp4 --method pos

# Web console: upload any of these files in Acts 1-4
make ui
```

Only the `attacked/` previews are H.264-compressed viewing copies of the 15 s injection window. The research attack itself uses **lossless FFV1** clips (~261 MB each, too large for Git) because H.264 compression destroys the pulse clue; do not use the preview MP4s to reproduce the reported attack numbers.

## Source and terms

The DFD clips are research data derived from the Google DeepFakeDetection / FaceForensics++ corpus. They are included here only as small demo samples. Obtain the full datasets from the official sources:

- FaceForensics++ / DFD: <https://github.com/ondyari/FaceForensics> (fill in the dataset access request form linked in `dataset/README.md`)
- UBFC-rPPG: <https://sites.google.com/view/ybenezeth/ubfcrppg>

If you use CardioBreak in research, cite the original dataset papers and follow each dataset's terms of use.
