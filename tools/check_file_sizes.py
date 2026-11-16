from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys


def tracked_files(root: pathlib.Path) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=root, capture_output=True, text=True, check=True
    )
    return [line for line in out.stdout.splitlines() if line]


def oversized_tracked_files(root: pathlib.Path, cap_mb: float) -> list[tuple[str, int]]:
    cap = int(cap_mb * 1024 * 1024)
    offenders = []
    for rel in tracked_files(root):
        p = root / rel
        if p.is_file() and p.stat().st_size > cap:
            offenders.append((rel, p.stat().st_size))
    return sorted(offenders, key=lambda x: -x[1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-mb", type=float, default=5)
    args = ap.parse_args()
    root = pathlib.Path(__file__).resolve().parent.parent
    offenders = oversized_tracked_files(root, args.cap_mb)
    for rel, size in offenders:
        print(f"OVERSIZED: {rel} ({size / 1e6:.1f} MB)", file=sys.stderr)
    return 1 if offenders else 0


if __name__ == "__main__":
    raise SystemExit(main())
