# CardioBreak Sample Clips

Small, ready-to-play clips included so a fresh clone can try CardioBreak without downloading any dataset.

## Matched real / fake pairs (DFD, 1920×1080, 24 fps)

Every clip in `samples/real/` has its matching fake in `samples/fake/` with the **same filename prefix** (and vice versa). The fake is the deepfake of that real clip's target actor in the same scene.

In DFD filenames `<target>_<source>__<scene>__<tag>.mp4`, the matching real clip is `<target>__<scene>.mp4` (the **first** number). All pairs below were checked with the project's DFD identity parser.

| Pair | Scene | Real clip (`samples/real/`) | Fake clip (`samples/fake/`) | Original DFD files (real → fake) |
|---|---|---|---|---|
| `01` | `kitchen_still` | `01_kitchen_still_real.mp4` (5.2 MB, 34 s) | `01_kitchen_still_fake.mp4` (5.0 MB, 33 s) | `16__kitchen_still.mp4` → `16_28__kitchen_still__U757192N.mp4` |
| `02` | `secret_conversation` | `02_secret_conversation_real.mp4` (6.6 MB, 41 s) | `02_secret_conversation_fake.mp4` (1.2 MB, 7 s) | `19__secret_conversation.mp4` → `19_24__secret_conversation__DL7X7M6I.mp4` |
| `03` | `talking_against_wall` | `03_talking_against_wall_real.mp4` (3.9 MB, 41 s) | `03_talking_against_wall_fake.mp4` (3.8 MB, 41 s) | `09__talking_against_wall.mp4` → `09_01__talking_against_wall__O8HNNX43.mp4` |
| `04` | `kitchen_still` | `04_kitchen_still_real.mp4` (5.0 MB, 36 s) | `04_kitchen_still_fake.mp4` (4.9 MB, 34 s) | `22__kitchen_still.mp4` → `22_10__kitchen_still__J2HR5HKH.mp4` |
| `05` | `outside_talking_still_laughing` | `05_outside_talking_still_laughing_real.mp4` (7.9 MB, 37 s) | `05_outside_talking_still_laughing_fake.mp4` (6.7 MB, 31 s) | `08__outside_talking_still_laughing.mp4` → `08_28__outside_talking_still_laughing__8BC35RFU.mp4` |
| `06` | `podium_speech_happy` | `06_podium_speech_happy_real.mp4` (6.6 MB, 47 s) | `06_podium_speech_happy_fake.mp4` (6.6 MB, 47 s) | `23__podium_speech_happy.mp4` → `23_19__podium_speech_happy__D1K19NUP.mp4` |
| `07` | `hugging_happy` | `07_hugging_happy_real.mp4` (13.8 MB, 39 s) | `07_hugging_happy_fake.mp4` (13.3 MB, 37 s) | `12__hugging_happy.mp4` → `12_06__hugging_happy__3K21NFNM.mp4` |
| `08` | `secret_conversation` | `08_secret_conversation_real.mp4` (6.0 MB, 42 s) | `08_secret_conversation_fake.mp4` (1.4 MB, 8 s) | `07__secret_conversation.mp4` → `07_12__secret_conversation__1MSOAVLL.mp4` |
| `09` | `talking_against_wall` | `09_talking_against_wall_real.mp4` (4.6 MB, 35 s) | `09_talking_against_wall_fake.mp4` (4.5 MB, 35 s) | `05__talking_against_wall.mp4` → `05_08__talking_against_wall__PRBCE28Z.mp4` |
| `10` | `meeting_serious` | `10_meeting_serious_real.mp4` (6.0 MB, 41 s) | `10_meeting_serious_fake.mp4` (6.1 MB, 41 s) | `02__meeting_serious.mp4` → `02_13__meeting_serious__CP5HFV3K.mp4` |

## Attacked previews (Variants A–D)

`samples/attacked/variant_a.mp4`, `variant_b.mp4`, `variant_c.mp4`, `variant_d.mp4` — 1.7 MB each, 1280×720, 24 fps, 15 s.

These are viewing copies of the pair `01` fake (`01_kitchen_still_fake.mp4`) with the Variant A (sine), B (HRV drift), C (per-patch jitter), and D (arterial harmonic + breathing) pulse injections.

Total sample folder: **~126 MB** (10 real + 10 fake + 4 attacked previews = 24 clips).

## Use them

```powershell
# Compare any real clip with its fake opposite (p / n switches clips)
python webcam_demo.py --video samples/real/01_kitchen_still_real.mp4 samples/fake/01_kitchen_still_fake.mp4 --method pos
python webcam_demo.py --video samples/real/02_secret_conversation_real.mp4 samples/fake/02_secret_conversation_fake.mp4 --method pos
python webcam_demo.py --video samples/real/05_outside_talking_still_laughing_real.mp4 samples/fake/05_outside_talking_still_laughing_fake.mp4 --method pos
python webcam_demo.py --video samples/real/07_hugging_happy_real.mp4 samples/fake/07_hugging_happy_fake.mp4 --method pos
python webcam_demo.py --video samples/real/10_meeting_serious_real.mp4 samples/fake/10_meeting_serious_fake.mp4 --method pos

# Play all real clips, or all fake clips
python webcam_demo.py --video samples/real --method pos
python webcam_demo.py --video samples/fake --method pos

# Play the four attacked previews
python webcam_demo.py --video samples/attacked --method pos

# Compare the unmodified pair-01 fake with its Variant B attacked copy
python webcam_demo.py --video samples/fake/01_kitchen_still_fake.mp4 samples/attacked/variant_b.mp4 --method pos

# Web console: upload any of these files in Acts 1-4
make ui
```

Only the `attacked/` previews are H.264-compressed viewing copies of the 15 s injection window. The research attack itself uses **lossless FFV1** clips (~261 MB each, too large for Git) because H.264 compression destroys the pulse clue; do not use the preview MP4s to reproduce the reported attack numbers. The real/fake pairs are the original compressed MP4s from the DFD dataset and can be used for viewer/console testing, but they are not the lossless FFV1 attack outputs.

## Source and terms

The DFD clips are research data derived from the Google DeepFakeDetection / FaceForensics++ corpus. They are included here only as small demo samples. Obtain the full datasets from the official sources:

- FaceForensics++ / DFD: <https://github.com/ondyari/FaceForensics> (fill in the dataset access request form linked in `dataset/README.md`)
- UBFC-rPPG: <https://sites.google.com/view/ybenezeth/ubfcrppg>

If you use CardioBreak in research, cite the original dataset papers and follow each dataset's terms of use.
