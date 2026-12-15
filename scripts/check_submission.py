#!/usr/bin/env python3
"""Pass/fail checker for the hard Analytics Cup 2.0 submission rules.

Exit code 0 when every check passes, 1 otherwise.

Checks:
  1. LICENSE.md exists in the repo root.
  2. README.md exists, has at most 1,000 words, and at most 2 figures/tables in total
     (Markdown images, HTML <img> tags and Markdown tables). Any table triggers a warning.
  3. No file under data/ is tracked by git.
  4. pytest passes (skip with --skip-tests).
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

MAX_WORDS = 1000
MAX_VISUALS = 2

IMG_MD = re.compile(r"!\[[^\]]*\]\([^)]+\)")
IMG_HTML = re.compile(r"<img\b", re.IGNORECASE)
TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")


def strip_code_blocks(text: str) -> tuple[str, str]:
    """Return (prose_without_code, code_only)."""
    prose, code, in_code = [], [], False
    for line in text.splitlines():
        if FENCE.match(line):
            in_code = not in_code
            continue
        (code if in_code else prose).append(line)
    return "\n".join(prose), "\n".join(code)


def count_words(text: str) -> int:
    text = IMG_MD.sub(" ", text)
    text = re.sub(r"<[^>]+>", " ", text)                    # HTML tags
    text = re.sub(r"\[([^\]]*)\]\([^)]+\)", r"\1", text)   # keep link text, drop URL
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'’.\-]*", text))


def count_tables(prose: str) -> int:
    return sum(1 for line in prose.splitlines() if TABLE_SEP.match(line))


def check_license(root: Path) -> tuple[bool, str]:
    ok = (root / "LICENSE.md").is_file()
    return ok, "LICENSE.md present" if ok else "LICENSE.md missing from repo root (exact filename required)"


def check_readme(root: Path) -> tuple[bool, list[str]]:
    path = root / "README.md"
    if not path.is_file():
        return False, ["README.md missing"]
    prose, code = strip_code_blocks(path.read_text(encoding="utf-8"))
    words_prose = count_words(prose)
    words_all = words_prose + count_words(code)
    images = len(IMG_MD.findall(prose)) + len(IMG_HTML.findall(prose))
    tables = count_tables(prose)
    visuals = images + tables
    msgs = [
        f"README words: {words_prose} excluding code blocks, {words_all} including (limit {MAX_WORDS})",
        f"README figures/tables: {images} images + {tables} tables = {visuals} (limit {MAX_VISUALS})",
    ]
    ok = True
    if words_all > MAX_WORDS:
        ok = False
        msgs.append(f"FAIL: README over {MAX_WORDS} words when code blocks are counted")
    elif words_prose > MAX_WORDS:
        ok = False
        msgs.append(f"FAIL: README over {MAX_WORDS} words")
    if visuals > MAX_VISUALS:
        ok = False
        msgs.append(f"FAIL: more than {MAX_VISUALS} figures/tables")
    if tables:
        msgs.append("WARN: Markdown table present; keep both slots for Figure 1 and Figure 2")
    return ok, msgs


def check_data_untracked(root: Path) -> tuple[bool, str]:
    try:
        out = subprocess.run(["git", "ls-files", "--", "data"], cwd=root, capture_output=True, text=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        return False, f"could not query git: {exc}"
    tracked = [f for f in out.stdout.splitlines() if f.strip() and not f.endswith(".gitkeep")]
    if tracked:
        shown = ", ".join(tracked[:5]) + (" ..." if len(tracked) > 5 else "")
        return False, f"{len(tracked)} file(s) under data/ tracked by git: {shown}"
    return True, "no data/ files tracked by git"


def check_tests(root: Path) -> tuple[bool, str]:
    res = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=root, capture_output=True, text=True)
    lines = [ln for ln in (res.stdout + res.stderr).strip().splitlines() if ln.strip()]
    summary = lines[-1] if lines else "no pytest output"
    return res.returncode == 0, f"pytest: {summary}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="repo root")
    parser.add_argument("--skip-tests", action="store_true", help="do not run pytest")
    args = parser.parse_args()
    root = args.root.resolve()

    results: list[bool] = []

    ok, msg = check_license(root)
    results.append(ok)
    print(("PASS " if ok else "FAIL ") + msg)

    ok, msgs = check_readme(root)
    results.append(ok)
    print(("PASS " if ok else "FAIL ") + "README.md")
    for m in msgs:
        print("     " + m)

    ok, msg = check_data_untracked(root)
    results.append(ok)
    print(("PASS " if ok else "FAIL ") + msg)

    if args.skip_tests:
        print("SKIP pytest (--skip-tests)")
    else:
        ok, msg = check_tests(root)
        results.append(ok)
        print(("PASS " if ok else "FAIL ") + msg)

    passed = all(results)
    print("\nRESULT: " + ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
