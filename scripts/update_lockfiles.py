#!/usr/bin/env python3
"""Regenerate platform-scoped hash-locked Python requirement files using uv."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON_VERSION = "3.12"
TARGETS: tuple[tuple[str, str], ...] = (
    ("requirements-lock-win-x64.txt", "x86_64-pc-windows-msvc"),
    ("requirements-lock-win-arm64.txt", "aarch64-pc-windows-msvc"),
    ("requirements-lock-macos-arm64.txt", "aarch64-apple-darwin"),
)


def main() -> int:
    uv_bin = shutil.which("uv")
    if not uv_bin:
        print("Error: 'uv' is required to regenerate lockfiles.", file=sys.stderr)
        return 1

    requirements_text = (ROOT / "requirements.txt").read_text(encoding="utf-8").strip()
    combined_input = f"{requirements_text}\npytest\n"

    with tempfile.TemporaryDirectory() as tmp_dir:
        input_file = Path(tmp_dir) / "requirements-ci.in"
        input_file.write_text(combined_input, encoding="utf-8")

        for output_name, platform in TARGETS:
            output_path = ROOT / output_name
            cmd = [
                uv_bin,
                "pip",
                "compile",
                str(input_file),
                "--python-version",
                PYTHON_VERSION,
                "--python-platform",
                platform,
                "--generate-hashes",
                "--no-annotate",
                "--custom-compile-command",
                "python scripts/update_lockfiles.py",
                "-o",
                str(output_path),
            ]
            print(f"Generating {output_name} for {platform} (Python {PYTHON_VERSION})...")
            result = subprocess.run(cmd, cwd=ROOT, check=False)
            if result.returncode != 0:
                return result.returncode

    print("All platform lockfiles regenerated successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
