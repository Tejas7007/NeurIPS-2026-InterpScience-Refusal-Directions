import pathlib
import subprocess
import sys

from tools.check_file_sizes import oversized_tracked_files


def test_no_oversized_tracked_files():
    root = pathlib.Path(__file__).resolve().parent.parent
    offenders = oversized_tracked_files(root, cap_mb=5)
    assert offenders == [], f"Oversized tracked files (> 5 MB): {offenders}"


def test_cli_exits_zero_when_clean():
    root = pathlib.Path(__file__).resolve().parent.parent
    r = subprocess.run(
        [sys.executable, "tools/check_file_sizes.py", "--cap-mb", "5"], cwd=root, check=False
    )
    assert r.returncode == 0
