import ast
import os
from pathlib import Path

import pytest

from modules.storage.archive_security import (
    ArchiveSecurityError,
    build_confined_export_path,
    build_confined_prefixed_export_path,
    ensure_confined_path,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

BOUNDARY_SPEAKER_NAMES = [
    "..",
    ".",
    "../evil",
    "../../outside",
    "a/../../b",
    "..\\evil",
    "..\\..\\outside",
    "a/b/c",
    "a\\b\\c",
    "/etc/passwd",
    "\\Windows\\System32",
    "C:\\Windows\\System32",
    "C:evil",
    "D:/secret",
    "\\\\server\\share\\file",
    "spk\x00name",
    "spk\nname",
    "spk\r\tname",
    "speaker...",
    "   ",
    "",
    None,
    "CON",
    "PRN",
    "AUX",
    "NUL",
    "COM1",
    "COM9",
    "LPT1",
    "LPT9",
    "con.txt",
    "Nul.xlsx",
]


@pytest.mark.parametrize("raw_name", BOUNDARY_SPEAKER_NAMES)
def test_build_confined_export_path_boundary_inputs_stay_inside_base_dir(tmp_path, raw_name):
    base_abs = os.path.abspath(tmp_path)
    result = build_confined_export_path(tmp_path, raw_name, suffix=".xlsx")

    assert os.path.commonpath([result, base_abs]) == base_abs
    assert result != base_abs
    assert os.path.dirname(result) == base_abs

    filename = os.path.basename(result)
    assert filename.endswith(".xlsx")
    assert not any(ord(ch) < 32 or ch in '<>:"/\\|?*' for ch in filename)
    assert filename.split(".", 1)[0].upper() not in WINDOWS_RESERVED_NAMES

    # Confirm the sanitized path can be safely created inside tmp_path.
    with open(result, "w", encoding="utf-8") as fh:
        fh.write("ok")
    assert os.path.isfile(result)


@pytest.mark.parametrize("raw_name", BOUNDARY_SPEAKER_NAMES)
def test_build_confined_prefixed_export_path_stays_inside_parent_dir(tmp_path, raw_name):
    out_file = tmp_path / "tone_export.xlsx"
    parent_abs = os.path.abspath(tmp_path)

    result = build_confined_prefixed_export_path(str(out_file), raw_name)

    assert os.path.commonpath([result, parent_abs]) == parent_abs
    assert result != parent_abs
    assert os.path.dirname(result) == parent_abs
    filename = os.path.basename(result)
    assert filename.startswith("tone_export_")
    assert filename.endswith(".xlsx")
    assert not any(ord(ch) < 32 or ch in '<>:"/\\|?*' for ch in filename)


def test_build_confined_prefixed_export_path_default_ext(tmp_path):
    out_file = tmp_path / "praat_bundle"
    result = build_confined_prefixed_export_path(
        str(out_file),
        "发音人甲",
        default_ext=".Collection",
    )
    assert os.path.dirname(result) == os.path.abspath(tmp_path)
    assert os.path.basename(result) == "praat_bundle_发音人甲.Collection"


@pytest.mark.parametrize(
    "unicode_name,suffix,expected_basename",
    [
        ("发音人甲", ".xlsx", "发音人甲.xlsx"),
        ("José", "_contour.png", "José_contour.png"),
        ("Müller", ".TextGrid", "Müller.TextGrid"),
        ("ʈʂʰaŋ˧˥", ".Collection", "ʈʂʰaŋ˧˥.Collection"),
        ("話者A", "_formant_table.xlsx", "話者A_formant_table.xlsx"),
        ("화자1", ".txt", "화자1.txt"),
    ],
)
def test_build_confined_export_path_preserves_valid_unicode(
    tmp_path, unicode_name, suffix, expected_basename
):
    result = build_confined_export_path(tmp_path, unicode_name, suffix=suffix)
    assert os.path.dirname(result) == os.path.abspath(tmp_path)
    assert os.path.basename(result) == expected_basename


def test_collision_avoidance_for_similar_and_duplicate_speaker_names(tmp_path):
    # Distinct raw names that sanitize to the same base token get distinct hashes.
    p_slash = build_confined_export_path(tmp_path, "a/b", suffix=".xlsx")
    p_colon = build_confined_export_path(tmp_path, "a:b", suffix=".xlsx")
    p_qmark = build_confined_export_path(tmp_path, "a?b", suffix=".xlsx")
    assert len({p_slash, p_colon, p_qmark}) == 3

    # Identical, case-folded, and whitespace-padded names deduplicate via used_names.
    used_names = set()
    p1 = build_confined_export_path(tmp_path, "Alice", suffix=".xlsx", used_names=used_names)
    p2 = build_confined_export_path(tmp_path, "Alice", suffix=".xlsx", used_names=used_names)
    p3 = build_confined_export_path(tmp_path, "alice", suffix=".xlsx", used_names=used_names)
    p4 = build_confined_export_path(tmp_path, "Alice ", suffix=".xlsx", used_names=used_names)

    basenames = [os.path.basename(p) for p in (p1, p2, p3, p4)]
    assert len({b.casefold() for b in basenames}) == 4
    assert basenames[0] == "Alice.xlsx"
    assert basenames[1] == "Alice_2.xlsx"
    assert basenames[2] == "alice_3.xlsx"
    assert basenames[3] == "Alice_4.xlsx"


def test_ensure_confined_path_rejects_unconfined_paths(tmp_path):
    outside = os.path.abspath(os.path.join(tmp_path, "..", "escape.txt"))
    with pytest.raises(ArchiveSecurityError):
        ensure_confined_path(tmp_path, outside)

    # ArchiveSecurityError inherits from ValueError for compatibility.
    with pytest.raises(ValueError):
        ensure_confined_path(tmp_path, str(tmp_path))

    with pytest.raises(ArchiveSecurityError):
        ensure_confined_path("", str(tmp_path / "a.txt"))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"suffix": "/../../escape.txt"},
        {"suffix": "\\..\\escape.txt"},
        {"suffix": "sub/file.txt"},
        {"suffix": "\x00.txt"},
        {"prefix": "../"},
        {"prefix": "..\\"},
    ],
)
def test_build_confined_export_path_rejects_unsafe_prefix_or_suffix(tmp_path, kwargs):
    with pytest.raises(ArchiveSecurityError):
        build_confined_export_path(tmp_path, "Alice", **kwargs)


def test_build_confined_helpers_reject_empty_base(tmp_path):
    with pytest.raises(ArchiveSecurityError):
        build_confined_export_path("", "Alice", suffix=".txt")
    with pytest.raises(ArchiveSecurityError):
        build_confined_prefixed_export_path("", "Alice")


@pytest.mark.parametrize(
    "rel_path",
    [
        "modules/gui/tree/tree_export_mixin.py",
        "modules/gui/chart_dialogs/export_dialog.py",
        "modules/cli_app/export_mixin.py",
    ],
)
def test_no_raw_speaker_name_os_path_join_remains(rel_path):
    source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=rel_path)

    imported_confined_helper = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "modules.storage.archive_security":
            names = {alias.name for alias in node.names}
            if "build_confined_export_path" in names:
                imported_confined_helper = True

        if isinstance(node, ast.Call):
            # Check for os.path.join(...) calls that reference s.name / speaker.name / spk.name
            func = node.func
            is_path_join = (
                isinstance(func, ast.Attribute)
                and func.attr == "join"
                and isinstance(func.value, ast.Attribute)
                and func.value.attr == "path"
                and isinstance(func.value.value, ast.Name)
                and func.value.value.id == "os"
            )
            if is_path_join:
                for arg in node.args:
                    for sub in ast.walk(arg):
                        if (
                            isinstance(sub, ast.Attribute)
                            and sub.attr == "name"
                            and isinstance(sub.value, ast.Name)
                            and sub.value.id in {"s", "speaker", "spk"}
                        ):
                            pytest.fail(
                                f"Raw os.path.join with {sub.value.id}.name found in "
                                f"{rel_path}:{node.lineno}"
                            )

    assert imported_confined_helper, f"{rel_path} must import build_confined_export_path"


def test_cli_export_separate_and_integrated_textgrid_confines_malicious_speakers(tmp_path):
    from types import SimpleNamespace
    from modules.cli_app.export_mixin import CLIExportMixin

    class _DummySpeakerManager:
        def __init__(self, speakers):
            self._speakers = speakers

        def get_all_speakers(self):
            return self._speakers

    class _DummyCLI(CLIExportMixin):
        SUPPORTED_EXPORT_FORMATS = ("txt", "xlsx", "formant_table", "collection", "textgrid")

        def __init__(self, speakers):
            self.speaker_manager = _DummySpeakerManager(speakers)
            self.current_speaker = speakers[0]
            self.params = {"analysis_mode": "f0"}
            self.recorded_paths = []
            self.emitted = []

        def _emit(self, ok, message="", **kwargs):
            self.emitted.append((ok, message, kwargs))

        def _build_integrated_summary(self, speakers):
            return {"count": len(speakers)}

        def _export_txt(self, out_path, structure, rule, speaker):
            self.recorded_paths.append(out_path)
            Path(out_path).write_text("txt", encoding="utf-8")

        def _export_formant_table(self, out_path, speakers):
            self.recorded_paths.append(out_path)
            Path(out_path).write_text("xlsx", encoding="utf-8")

        def _export_collection(self, out_path, structure, speaker, binary=True):
            self.recorded_paths.append(out_path)
            Path(out_path).write_text("col", encoding="utf-8")

        def _export_textgrid(self, out_path, structure, speaker, emit_output=True):
            self.recorded_paths.append(out_path)
            Path(out_path).write_text("tg", encoding="utf-8")

    crafted_names = ["../../escape", "C:\\Windows\\evil", "CON", "发音人甲", "发音人甲"]
    speakers = [
        SimpleNamespace(
            id=f"spk_{idx}",
            name=name,
            items={"i1": {"group": "默认组", "is_excluded": False}},
            cli_groups=["默认组"],
            tab_mode="长音频切分",
            last_params={},
        )
        for idx, name in enumerate(crafted_names)
    ]

    for fmt, target in [
        ("txt", "separate"),
        ("formant_table", "separate"),
        ("collection", "separate"),
        ("textgrid", "separate"),
        ("textgrid", "integrated"),
    ]:
        out_dir = tmp_path / f"{fmt}_{target}"
        cli = _DummyCLI(speakers)
        cli.do_export(f'{fmt} "{out_dir}" target={target}')

        assert cli.emitted and cli.emitted[-1][0] is True
        assert len(cli.recorded_paths) == len(speakers)
        assert len({p.casefold() for p in cli.recorded_paths}) == len(speakers)
        out_abs = os.path.abspath(out_dir)
        for p in cli.recorded_paths:
            assert os.path.commonpath([os.path.abspath(p), out_abs]) == out_abs
            assert os.path.dirname(os.path.abspath(p)) == out_abs
            assert os.path.isfile(p)

    # Logical speaker names must remain completely unchanged.
    assert [s.name for s in speakers] == crafted_names

