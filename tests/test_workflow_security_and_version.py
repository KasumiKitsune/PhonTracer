from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS_DIR = ROOT / ".github" / "workflows"

# GitHub Actions contexts that may carry attacker-controlled strings and must
# never be interpolated directly into shell `run:` blocks.
UNTRUSTED_EXPRESSION_RE = re.compile(
    r"\$\{\{[^}]*\bgithub\.(?:"
    r"ref_name"
    r"|head_ref"
    r"|base_ref"
    r"|ref\b"
    r"|event\.(?:issue|pull_request|comment|review|discussion)\.(?:title|body|head\.ref|head\.label)"
    r"|event\.head_commit\.message"
    r"|event\.commits\[[^\]]*\]\.message"
    r")[^}]*\}\}"
)


def _load_check_release_version():
    module_path = ROOT / "scripts" / "check_release_version.py"
    spec = importlib.util.spec_from_file_location("check_release_version", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _extract_run_blocks(yaml_text: str) -> list[tuple[int, str]]:
    """Extract all step `run:` blocks from a GitHub Actions workflow YAML file.

    Uses a lightweight indentation-aware parser so tests do not require PyYAML.
    Returns a list of ``(start_line_number, run_script_text)`` tuples.
    """
    lines = yaml_text.splitlines()
    blocks: list[tuple[int, str]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        match = re.match(r"^(\s*)(?:-\s+)?run:\s*(.*)$", line)
        if not match:
            i += 1
            continue

        key_indent = len(match.group(1))
        if line[key_indent:].startswith("- "):
            key_indent += 2
        remainder = match.group(2).strip()
        start_line = i + 1

        if remainder and not re.match(r"^[|>][-+]?\d*(?:\s+#.*)?$", remainder):
            blocks.append((start_line, remainder))
            i += 1
            continue

        block_lines: list[str] = []
        i += 1
        while i < len(lines):
            next_line = lines[i]
            if not next_line.strip():
                block_lines.append("")
                i += 1
                continue
            next_indent = len(next_line) - len(next_line.lstrip(" "))
            if next_indent <= key_indent:
                break
            block_lines.append(next_line)
            i += 1

        blocks.append((start_line, "\n".join(block_lines)))

    return blocks


def test_extract_run_blocks_detects_unsafe_interpolation():
    sample_workflow = """
jobs:
  build:
    steps:
      - name: Safe inline
        run: echo ok
      - name: Unsafe multiline
        shell: pwsh
        run: |
          & iscc /DMyAppVersion="${{ github.ref_name }}" installer.iss
      - name: Safe with input
        uses: softprops/action-gh-release@v3
        with:
          name: PhonTracer ${{ github.ref_name }}
"""
    blocks = _extract_run_blocks(sample_workflow)
    assert len(blocks) == 2
    assert not UNTRUSTED_EXPRESSION_RE.search(blocks[0][1])
    assert UNTRUSTED_EXPRESSION_RE.search(blocks[1][1])


def test_no_workflow_run_block_interpolates_untrusted_github_expressions():
    workflow_files = sorted(
        list(WORKFLOWS_DIR.glob("*.yml")) + list(WORKFLOWS_DIR.glob("*.yaml"))
    )
    assert workflow_files, "Expected at least one GitHub Actions workflow file"

    violations: list[str] = []
    for workflow_path in workflow_files:
        text = workflow_path.read_text(encoding="utf-8")
        for start_line, run_script in _extract_run_blocks(text):
            for match in UNTRUSTED_EXPRESSION_RE.finditer(run_script):
                violations.append(
                    f"{workflow_path.name}:{start_line}: unsafe expression {match.group(0)}"
                )

    assert not violations, "Unsafe GitHub expression interpolation in run: blocks:\n" + "\n".join(
        violations
    )


@pytest.mark.parametrize(
    "workflow_name",
    ["package-windows.yml", "package-windows-arm64.yml"],
)
def test_windows_packaging_workflows_harden_version_and_permissions(workflow_name: str):
    text = (WORKFLOWS_DIR / workflow_name).read_text(encoding="utf-8")

    # Workflow-level permissions must be read-only; write is scoped to tag-gated release job.
    assert re.search(r"^permissions:\s*\n  contents:\s*read\b", text, flags=re.MULTILINE), (
        f"{workflow_name} must set workflow-level permissions: contents: read"
    )
    assert not re.search(r"^permissions:\s*\n  contents:\s*write\b", text, flags=re.MULTILINE), (
        f"{workflow_name} must not grant workflow-level contents: write"
    )
    assert re.search(
        r"^  release:\s*\n(?:    .*\n)*?    if:\s*startsWith\(github\.ref,\s*'refs/tags/'\)\s*\n"
        r"(?:    .*\n)*?    permissions:\s*\n      contents:\s*write\b",
        text,
        flags=re.MULTILINE,
    ), f"{workflow_name} must gate contents: write to a tag-only release job"

    # Inno Setup step must pass github.ref_name and github.ref_type through env:
    assert "APP_VERSION: ${{ github.ref_name }}" in text
    assert "REF_TYPE: ${{ github.ref_type }}" in text

    # Strict semver allowlist and safe single-element argument passing to iscc.
    assert r"^v?\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$" in text
    assert '"/DMyAppVersion=$appVersion"' in text
    assert '/DMyAppVersion="${{ github.ref_name }}"' not in text


@pytest.mark.parametrize(
    ("candidate", "expected"),
    [
        ("1.0.0", True),
        ("2.13.4-rc.1", True),
        ("1.0.0+build.2026", True),
        ("1.0.0-alpha.1+exp.sha.5114f85", True),
        ("v1.0.0", False),
        ("1.0", False),
        ("feature/ui-fix", False),
        ('1.0.0"; Start-Process calc; #', False),
        ("", False),
    ],
)
def test_check_release_version_semver_pattern(candidate: str, expected: bool):
    mod = _load_check_release_version()
    assert bool(mod.SEMVER_PATTERN.fullmatch(candidate)) is expected


def test_check_release_version_tag_ref_matches(monkeypatch, capsys):
    mod = _load_check_release_version()
    current_version = mod.collect_versions()["主程序 modules/version.py"]

    monkeypatch.setenv("GITHUB_REF_TYPE", "tag")
    monkeypatch.setenv("GITHUB_REF_NAME", f"v{current_version}")

    rc = mod.main([])
    captured = capsys.readouterr()
    assert rc == 0
    assert f"版本一致：{current_version}" in captured.out


def test_check_release_version_tag_ref_mismatch_fails(monkeypatch, capsys):
    mod = _load_check_release_version()

    monkeypatch.setenv("GITHUB_REF_TYPE", "tag")
    monkeypatch.setenv("GITHUB_REF_NAME", "v99.99.99")

    rc = mod.main([])
    captured = capsys.readouterr()
    assert rc == 1
    assert "版本不一致" in captured.err


def test_check_release_version_tag_ref_malicious_payload_fails(monkeypatch, capsys):
    mod = _load_check_release_version()

    monkeypatch.setenv("GITHUB_REF_TYPE", "tag")
    monkeypatch.setenv("GITHUB_REF_NAME", 'v1.0.0"; Start-Process calc; #')

    rc = mod.main([])
    captured = capsys.readouterr()
    assert rc == 1
    assert "版本不一致" in captured.err


def test_check_release_version_branch_ref_ignores_non_semver_branch_name(monkeypatch, capsys):
    mod = _load_check_release_version()
    current_version = mod.collect_versions()["主程序 modules/version.py"]

    monkeypatch.setenv("GITHUB_REF_TYPE", "branch")
    monkeypatch.setenv("GITHUB_REF_NAME", "feature/ui-fix")

    rc = mod.main([])
    captured = capsys.readouterr()
    assert rc == 0
    assert f"版本一致：{current_version}" in captured.out


def test_check_release_version_expected_flag_overrides_tag_env(monkeypatch, capsys):
    mod = _load_check_release_version()
    current_version = mod.collect_versions()["主程序 modules/version.py"]

    monkeypatch.setenv("GITHUB_REF_TYPE", "tag")
    monkeypatch.setenv("GITHUB_REF_NAME", "v99.99.99")

    rc = mod.main(["--expected", f"v{current_version}"])
    captured = capsys.readouterr()
    assert rc == 0
    assert f"版本一致：{current_version}" in captured.out
