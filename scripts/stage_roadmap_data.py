"""Inventory the supplied Drive and stage the original UBFC crash-reproduction clip.

Requires the optional ``gdown`` download helper. DFD sources are reused from
the completed Step 4.2 run; no source video or portable cache is rewritten.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib import import_module
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import requests
import gdown

from pulse_attacker import _atomic_write_json

DRIVE_ID = "1FOFKjwQAWsqsZ958UAOtzy1g_iSNugil"


def list_folder(folder_id: str) -> dict:
    parser = import_module("gdown.download_folder")._parse_embedded_folder_view
    with requests.Session() as session:
        name, children = parser(
            sess=session, folder_id=folder_id, verify=True, timeout=(15, 45),
        )
    return dict(id=folder_id, name=name, children=[
        dict(id=entry[0], name=entry[1], mime_type=entry[2]) for entry in children
    ])


def download(task: tuple[dict, Path]) -> dict:
    entry, destination = task
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.is_file():
        temporary = destination.with_suffix(destination.suffix + ".download")
        try:
            # gdown handles Drive's large-file confirmation page and resumable
            # transfers; the plain uc?export endpoint does not.
            gdown.download(
                id=entry["id"], output=str(temporary), quiet=True, resume=True,
                timeout=(30, 120), retries=2,
            )
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    with destination.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(f"Staged {destination.relative_to(ROOT)} ({destination.stat().st_size:,} bytes)", flush=True)
    return dict(id=entry["id"], path=destination.relative_to(ROOT).as_posix(),
                bytes=destination.stat().st_size, sha256=digest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "cache/roadmap")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/step42")
    args = parser.parse_args()
    root = list_folder(DRIVE_ID)
    children = {entry["name"]: entry for entry in root["children"]}
    ubfc = list_folder(children["ubfc_rppg"]["id"])
    subject = list_folder(next(entry["id"] for entry in ubfc["children"] if entry["name"] == "6-gt"))
    cache = list_folder(children["cache"]["id"])
    rgb = list_folder(next(entry["id"] for entry in cache["children"] if entry["name"] == "rgb_signals"))
    dfd = list_folder(children["dfd_dataset"]["id"])
    tasks = [(entry, args.data_dir / "ubfc_rppg/6-gt" / entry["name"])
             for entry in subject["children"] if entry["name"] in ("vid.avi", "gtdump.xmp")]
    tasks += [(entry, args.data_dir / "cache/rgb_signals" / entry["name"])
              for entry in rgb["children"] if entry["name"].endswith(".npz")]
    if len(tasks) != 10:
        raise ValueError("Expected the original AVI/ground truth and eight portable RGB caches")
    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(download, tasks))
    report = dict(
        source="https://drive.google.com/drive/folders/" + DRIVE_ID,
        root=root, inspected_folders=[ubfc, subject, cache, rgb, dfd], records=records,
        ffpp_c23_available=False,
        ffpp_note="No FF++ corpus is present at the shared root or inside dfd_dataset; DFD is a separate corpus.",
        ffpp_official_access="https://github.com/ondyari/FaceForensics#access",
    )
    _atomic_write_json(args.work_dir / "data_availability.json", report)
    print(json.dumps({"staged_files": len(records), "bytes": sum(row["bytes"] for row in records),
                      "dfd_children": [entry["name"] for entry in dfd["children"]],
                      "ffpp_c23_available": False}, indent=2), flush=True)


if __name__ == "__main__":
    main()
