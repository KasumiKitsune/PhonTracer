"""Static supply-chain policy checks for GitHub Actions workflows and lockfiles."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS_DIR = ROOT / ".github" / "workflows"
EXPECTED_WORKFLOWS = {
    "ci.yml",
    "package-windows.yml",
    "package-windows-arm64.yml",
    "package-macos.yml",
}

SHA_USES_RE = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")
PIP_INSTALL_RE = re.compile(r"(?:^|[;&|]\s*)(?:python(?:3)?\s+-m\s+)?pip\s+install\b")
LOCKFILE_ARG_RE = re.compile(r"(?:-r|--requirement)\s+([^\s'\"`]+)")
PACKAGE_PIN_RE = re.compile(r"^[A-Za-z0-9_.-]+==[^\s\\]+(?:\s*\\)?$")
HASH_LINE_RE = re.compile(r"^--hash=sha256:[0-9a-f]{64}(?:\s*\\)?$")


@dataclass
class StepInfo:
    name: str = ""
    uses: str | None = None
    uses_raw: str | None = None
    with_map: dict[str, str] = field(default_factory=dict)
    run_lines: list[str] = field(default_factory=list)


@dataclass
class JobInfo:
    job_id: str
    permissions: dict[str, str] = field(default_factory=dict)
    needs: str | None = None
    if_expr: str | None = None
    steps: list[StepInfo] = field(default_factory=list)


@dataclass
class WorkflowInfo:
    top_permissions: dict[str, str] = field(default_factory=dict)
    jobs: dict[str, JobInfo] = field(default_factory=dict)


def _strip_comment(value: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(value):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or value[idx - 1].isspace():
                return value[:idx].strip()
    return value.strip()


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def parse_workflow(text: str) -> WorkflowInfo:
    """Parse the security-relevant structure of a GitHub Actions workflow YAML."""
    info = WorkflowInfo()
    lines = text.splitlines()
    n = len(lines)
    i = 0

    while i < n:
        raw = lines[i]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue

        indent = _indent_of(raw)

        # Top-level permissions
        if indent == 0 and stripped.startswith("permissions:"):
            rest = _strip_comment(stripped[len("permissions:") :])
            if rest:
                info.top_permissions["__shorthand__"] = _unquote(rest)
                i += 1
            else:
                i += 1
                while i < n:
                    sub = lines[i]
                    sub_stripped = sub.strip()
                    if not sub_stripped or sub_stripped.startswith("#"):
                        i += 1
                        continue
                    if _indent_of(sub) == 0:
                        break
                    if ":" in sub_stripped:
                        k, v = sub_stripped.split(":", 1)
                        info.top_permissions[k.strip()] = _unquote(_strip_comment(v))
                    i += 1
            continue

        # Top-level jobs
        if indent == 0 and stripped == "jobs:":
            i += 1
            job_indent: int | None = None
            while i < n:
                jline = lines[i]
                jstripped = jline.strip()
                if not jstripped or jstripped.startswith("#"):
                    i += 1
                    continue
                jindent = _indent_of(jline)
                if jindent == 0:
                    break
                if job_indent is None:
                    job_indent = jindent
                if jindent == job_indent and jstripped.endswith(":"):
                    job_id = jstripped[:-1].strip()
                    job = JobInfo(job_id=job_id)
                    info.jobs[job_id] = job
                    i += 1
                    i = _parse_job_body(lines, i, job_indent, job)
                    continue
                i += 1
            continue

        i += 1

    return info


def _parse_job_body(lines: list[str], start: int, job_indent: int, job: JobInfo) -> int:
    n = len(lines)
    i = start
    while i < n:
        raw = lines[i]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        indent = _indent_of(raw)
        if indent <= job_indent:
            break

        if stripped.startswith("permissions:"):
            perm_indent = indent
            rest = _strip_comment(stripped[len("permissions:") :])
            if rest:
                job.permissions["__shorthand__"] = _unquote(rest)
                i += 1
            else:
                i += 1
                while i < n:
                    sub = lines[i]
                    sub_stripped = sub.strip()
                    if not sub_stripped or sub_stripped.startswith("#"):
                        i += 1
                        continue
                    if _indent_of(sub) <= perm_indent:
                        break
                    if ":" in sub_stripped:
                        k, v = sub_stripped.split(":", 1)
                        job.permissions[k.strip()] = _unquote(_strip_comment(v))
                    i += 1
            continue

        if stripped.startswith("needs:"):
            job.needs = _unquote(_strip_comment(stripped[len("needs:") :]))
            i += 1
            continue

        if stripped.startswith("if:"):
            job.if_expr = _unquote(_strip_comment(stripped[len("if:") :]))
            i += 1
            continue

        if stripped == "steps:":
            steps_indent = indent
            i += 1
            i = _parse_steps(lines, i, steps_indent, job)
            continue

        i += 1
    return i


def _parse_steps(lines: list[str], start: int, steps_indent: int, job: JobInfo) -> int:
    n = len(lines)
    i = start
    current_step: StepInfo | None = None
    step_item_indent: int | None = None

    while i < n:
        raw = lines[i]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        indent = _indent_of(raw)
        if indent < steps_indent:
            break
        if indent == steps_indent and not stripped.startswith("- "):
            break

        if stripped.startswith("- ") and (step_item_indent is None or indent == step_item_indent):
            step_item_indent = indent
            current_step = StepInfo()
            job.steps.append(current_step)
            after_dash = stripped[2:].strip()
            field_indent = indent + 2
            i = _consume_step_field(lines, i, field_indent, after_dash, current_step)
            continue

        if current_step is not None:
            i = _consume_step_field(lines, i, indent, stripped, current_step)
            continue

        i += 1

    return i


def _consume_step_field(
    lines: list[str], idx: int, field_indent: int, content: str, step: StepInfo
) -> int:
    n = len(lines)
    if content.startswith("name:"):
        step.name = _unquote(_strip_comment(content[len("name:") :]))
        return idx + 1

    if content.startswith("uses:"):
        raw_val = content[len("uses:") :].strip()
        step.uses_raw = raw_val
        step.uses = _unquote(_strip_comment(raw_val))
        return idx + 1

    if content.startswith("with:"):
        i = idx + 1
        while i < n:
            sub = lines[i]
            sub_stripped = sub.strip()
            if not sub_stripped or sub_stripped.startswith("#"):
                i += 1
                continue
            sub_indent = _indent_of(sub)
            if sub_indent <= field_indent:
                break
            if ":" in sub_stripped:
                k, v = sub_stripped.split(":", 1)
                step.with_map[k.strip()] = _unquote(_strip_comment(v))
            i += 1
        return i

    if content.startswith("run:"):
        rest = content[len("run:") :].strip()
        if rest in ("|", "|-", "|+", ">", ">-", ">+"):
            i = idx + 1
            block_indent: int | None = None
            while i < n:
                sub = lines[i]
                sub_stripped = sub.strip()
                if not sub_stripped:
                    i += 1
                    continue
                sub_indent = _indent_of(sub)
                if sub_indent <= field_indent:
                    break
                if block_indent is None:
                    block_indent = sub_indent
                step.run_lines.append(sub[block_indent:].rstrip())
                i += 1
            return i
        step.run_lines.append(_unquote(rest))
        return idx + 1

    return idx + 1


def collect_policy_violations(workflow_name: str, text: str) -> list[str]:
    """Return a list of security policy violations for a single workflow."""
    wf = parse_workflow(text)
    violations: list[str] = []

    if wf.top_permissions.get("contents") != "read":
        violations.append(
            f"{workflow_name}: top-level permissions must set 'contents: read', "
            f"got {wf.top_permissions!r}"
        )

    if not wf.jobs:
        violations.append(f"{workflow_name}: workflow defines no jobs")

    for job_id, job in wf.jobs.items():
        if job_id != "release" and job.permissions.get("contents") == "write":
            violations.append(
                f"{workflow_name}: non-release job '{job_id}' must not grant 'contents: write'"
            )

        if job_id == "release":
            if job.permissions.get("contents") != "write":
                violations.append(
                    f"{workflow_name}: release job must explicitly grant 'contents: write'"
                )
            if job.needs != "build":
                violations.append(
                    f"{workflow_name}: release job must declare 'needs: build', got {job.needs!r}"
                )
            if job.if_expr != "startsWith(github.ref, 'refs/tags/')":
                violations.append(
                    f"{workflow_name}: release job must guard with tag ref check, got {job.if_expr!r}"
                )

        for step in job.steps:
            if step.uses is not None:
                if not SHA_USES_RE.fullmatch(step.uses):
                    violations.append(
                        f"{workflow_name} ({job_id}): action '{step.uses}' is not pinned to a 40-hex commit SHA"
                    )
                if step.uses.startswith("actions/checkout@"):
                    if step.with_map.get("persist-credentials") != "false":
                        violations.append(
                            f"{workflow_name} ({job_id}): actions/checkout must set 'persist-credentials: false'"
                        )

            for line in step.run_lines:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                if PIP_INSTALL_RE.search(stripped):
                    if job_id == "release":
                        violations.append(
                            f"{workflow_name} ({job_id}): release job must not run pip install: {stripped}"
                        )
                    if "--require-hashes" not in stripped:
                        violations.append(
                            f"{workflow_name} ({job_id}): pip install omits '--require-hashes': {stripped}"
                        )
                    if "--no-deps" not in stripped:
                        violations.append(
                            f"{workflow_name} ({job_id}): pip install omits '--no-deps': {stripped}"
                        )
                    if "--upgrade" in stripped and "pyinstaller" in stripped.lower():
                        violations.append(
                            f"{workflow_name} ({job_id}): unpinned pyinstaller upgrade is forbidden: {stripped}"
                        )

    return violations


def test_expected_workflows_present():
    workflow_files = {p.name for p in WORKFLOWS_DIR.glob("*.yml")}
    assert EXPECTED_WORKFLOWS.issubset(workflow_files)


def test_all_workflows_comply_with_supply_chain_policy():
    workflow_paths = sorted(WORKFLOWS_DIR.glob("*.yml"))
    assert workflow_paths, "No GitHub Actions workflow files found"

    all_violations: list[str] = []
    for path in workflow_paths:
        text = path.read_text(encoding="utf-8")
        all_violations.extend(collect_policy_violations(path.name, text))

    assert not all_violations, "\n".join(all_violations)


def test_release_workflows_split_build_and_release_jobs():
    for name in ("package-windows.yml", "package-windows-arm64.yml", "package-macos.yml"):
        wf = parse_workflow((WORKFLOWS_DIR / name).read_text(encoding="utf-8"))
        assert "build" in wf.jobs, f"{name}: missing 'build' job"
        assert "release" in wf.jobs, f"{name}: missing 'release' job"
        assert wf.jobs["build"].permissions.get("contents") != "write"
        assert wf.jobs["release"].permissions.get("contents") == "write"

        build_uses = [s.uses for s in wf.jobs["build"].steps if s.uses]
        release_uses = [s.uses for s in wf.jobs["release"].steps if s.uses]
        assert any(u.startswith("actions/upload-artifact@") for u in build_uses), (
            f"{name}: build job must upload build artifacts"
        )
        assert not any(u.startswith("softprops/action-gh-release@") for u in build_uses), (
            f"{name}: build job must not publish GitHub Releases directly"
        )
        assert any(u.startswith("actions/download-artifact@") for u in release_uses), (
            f"{name}: release job must download build artifacts"
        )
        assert any(u.startswith("softprops/action-gh-release@") for u in release_uses), (
            f"{name}: release job must publish via softprops/action-gh-release"
        )


def test_referenced_lockfiles_exist_and_are_fully_hashed():
    referenced_lockfiles: set[str] = set()
    for path in sorted(WORKFLOWS_DIR.glob("*.yml")):
        wf = parse_workflow(path.read_text(encoding="utf-8"))
        for job in wf.jobs.values():
            for step in job.steps:
                for line in step.run_lines:
                    if PIP_INSTALL_RE.search(line.strip()):
                        for match in LOCKFILE_ARG_RE.finditer(line):
                            referenced_lockfiles.add(match.group(1))

    assert referenced_lockfiles == {
        "requirements-lock-win-x64.txt",
        "requirements-lock-win-arm64.txt",
        "requirements-lock-macos-arm64.txt",
    }

    for lockfile_name in sorted(referenced_lockfiles):
        lock_path = ROOT / lockfile_name
        assert lock_path.is_file(), f"Missing referenced lockfile: {lockfile_name}"

        package_count = 0
        current_pkg: str | None = None
        current_hashes = 0

        for raw_line in lock_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("--hash="):
                assert HASH_LINE_RE.fullmatch(line), (
                    f"{lockfile_name}: malformed hash line: {line}"
                )
                assert current_pkg is not None, (
                    f"{lockfile_name}: orphan hash line without package: {line}"
                )
                current_hashes += 1
            else:
                if current_pkg is not None:
                    assert current_hashes > 0, (
                        f"{lockfile_name}: package '{current_pkg}' has no SHA-256 hashes"
                    )
                assert PACKAGE_PIN_RE.fullmatch(line), (
                    f"{lockfile_name}: unpinned requirement line: {line}"
                )
                current_pkg = line.rstrip("\\").strip()
                current_hashes = 0
                package_count += 1

        if current_pkg is not None:
            assert current_hashes > 0, (
                f"{lockfile_name}: package '{current_pkg}' has no SHA-256 hashes"
            )
        assert package_count >= 10, f"{lockfile_name}: unexpectedly few locked packages"


def test_dependabot_config_tracks_actions_and_pip():
    dependabot_path = ROOT / ".github" / "dependabot.yml"
    assert dependabot_path.is_file(), "Missing .github/dependabot.yml"
    text = dependabot_path.read_text(encoding="utf-8")
    assert "github-actions" in text
    assert "pip" in text


def test_policy_checker_detects_violations():
    bad_workflow = """\
name: Bad Workflow
on: [push]
permissions:
  contents: write
jobs:
  build:
    runs-on: ubuntu-latest
    permissions:
      contents: write
    steps:
      - uses: actions/checkout@v6
      - run: |
          pip install --upgrade pyinstaller
          pip install -r requirements.txt
"""
    violations = collect_policy_violations("bad.yml", bad_workflow)
    joined = "\n".join(violations)
    assert "top-level permissions must set 'contents: read'" in joined
    assert "non-release job 'build' must not grant 'contents: write'" in joined
    assert "not pinned to a 40-hex commit SHA" in joined
    assert "persist-credentials: false" in joined
    assert "omits '--require-hashes'" in joined
    assert "unpinned pyinstaller upgrade is forbidden" in joined
