"""Build the submission zip: code, results and paper, without study/.

Packs the last COMMIT (HEAD), not the working tree: commit first.
Untracked and git-ignored files (raw data, logs, .venv, LaTeX build files)
are never included.

Usage (from anywhere inside the repository)::

    python study/make_submission.py              # -> AM01_submission.zip in the project root
    python study/make_submission.py -o out.zip
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE = ["study"]  # paths kept in the repository for study, not submitted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", type=Path, default=ROOT / "AM01_submission.zip")
    parser.add_argument("--prefix", default="AM01/", help="top-level folder inside the zip")
    args = parser.parse_args()

    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                           cwd=ROOT, capture_output=True, text=True, check=True).stdout
    if dirty.strip():
        print("WARNING: uncommitted changes are NOT included (the zip packs HEAD):",
              file=sys.stderr)
        print(dirty, file=sys.stderr)

    pathspec = ["."] + [f":(exclude){p}" for p in EXCLUDE]
    subprocess.run(["git", "archive", "--format=zip", f"--prefix={args.prefix}",
                    "-o", str(args.output.resolve()), "HEAD", "--", *pathspec],
                   cwd=ROOT, check=True)

    with zipfile.ZipFile(args.output) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        size = sum(i.file_size for i in zf.infolist())
    print(f"{args.output}: {len(names)} files, {size / 1e6:.1f} MB uncompressed")


if __name__ == "__main__":
    main()
