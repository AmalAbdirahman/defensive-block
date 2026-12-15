#!/usr/bin/env python3
"""Fetch the 20 SkillCorner A-League 2024/25 open-data matches into data/matches/{id}/.

Source: github.com/SkillCorner/opendata, pinned to commit 4340d27 (14 Sep 2026). Tracking files are stored with
Git LFS, so they are fetched from media.githubusercontent.com; the rest from raw.githubusercontent.com.
Existing complete files are skipped. Standard library only.

  python scripts/download_data.py                       # download
  python scripts/download_data.py --from-clone ../opendata   # copy from a local clone instead
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

COMMIT = "4340d27"
REPO = "SkillCorner/opendata"
MATCH_IDS = [
    1874553, 1886347, 1899585, 1925299, 1927964, 1953632, 1959846, 1986691, 1996435, 1996436,
    2006229, 2006363, 2007448, 2007721, 2010085, 2011166, 2013725, 2015213, 2016236, 2017461,
]
SUFFIXES = ["match.json", "dynamic_events.csv", "phases_of_play.csv", "tracking_extrapolated.jsonl"]
LFS_POINTER = b"version https://git-lfs"


def url_for(mid: int, suffix: str) -> str:
    rel = f"data/matches/{mid}/{mid}_{suffix}"
    if suffix.endswith(".jsonl"):
        return f"https://media.githubusercontent.com/media/{REPO}/{COMMIT}/{rel}"
    return f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{rel}"


def is_complete(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    with open(path, "rb") as f:
        return not f.read(len(LFS_POINTER)).startswith(LFS_POINTER)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--from-clone", type=Path, help="path to a local clone of SkillCorner/opendata (LFS pulled)")
    args = ap.parse_args()

    failures = 0
    for mid in MATCH_IDS:
        out_dir = Path(args.data_dir) / "matches" / str(mid)
        out_dir.mkdir(parents=True, exist_ok=True)
        for suffix in SUFFIXES:
            dest = out_dir / f"{mid}_{suffix}"
            if is_complete(dest):
                continue
            tmp = dest.with_suffix(dest.suffix + ".part")
            try:
                if args.from_clone:
                    shutil.copyfile(args.from_clone / "data" / "matches" / str(mid) / dest.name, tmp)
                else:
                    with urllib.request.urlopen(url_for(mid, suffix), timeout=120) as r, open(tmp, "wb") as f:
                        shutil.copyfileobj(r, f, length=1 << 20)
                tmp.replace(dest)
                if not is_complete(dest):
                    raise RuntimeError("received a Git LFS pointer, not the file")
                print(f"ok   {dest}")
            except Exception as exc:  # report and continue with the other files
                failures += 1
                tmp.unlink(missing_ok=True)
                print(f"FAIL {dest}: {exc}", file=sys.stderr)
    print(f"{len(MATCH_IDS)} matches, {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
