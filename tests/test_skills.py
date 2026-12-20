import importlib.util
from pathlib import Path

import pytest

SKILLS = Path(__file__).parents[1] / "src" / "codeact_local" / "sandbox" / "skills.py"
spec = importlib.util.spec_from_file_location("skills", SKILLS)
skills = importlib.util.module_from_spec(spec)
spec.loader.exec_module(skills)


@pytest.fixture
def f(tmp_path):
    p = tmp_path / "a.py"
    p.write_text("line1\nline2\nline3\nline4\n")
    return p


def test_edit_lines_replace(f):
    skills.edit_lines(str(f), 2, 3, "TWO\nTHREE\nEXTRA")
    assert f.read_text() == "line1\nTWO\nTHREE\nEXTRA\nline4\n"


def test_edit_lines_insert(f):
    skills.edit_lines(str(f), 2, 1, "NEW")
    assert f.read_text().splitlines() == ["line1", "NEW", "line2", "line3", "line4"]


def test_edit_lines_bad_range_leaves_file(f, capsys):
    before = f.read_text()
    skills.edit_lines(str(f), 9, 10, "x")
    assert f.read_text() == before
    assert "invalid" in capsys.readouterr().out


def test_open_file_numbers_lines(f, capsys):
    skills.open_file(str(f), 3, window=2)
    out = capsys.readouterr().out
    assert "3| line3" in out and "4| line4" in out


def test_search_and_find(tmp_path, capsys):
    (tmp_path / "x.py").write_text("foo\nbar foo\n")
    skills.search_file("foo", str(tmp_path / "x.py"))
    skills.find_file("*.py", str(tmp_path))
    out = capsys.readouterr().out
    assert "2 matches" in out and "x.py" in out


def test_replace_text_unique(f):
    skills.replace_text(str(f), "line2\n", "TWO\n")
    assert f.read_text() == "line1\nTWO\nline3\nline4\n"


def test_replace_text_missing_or_ambiguous(f, capsys):
    before = f.read_text()
    skills.replace_text(str(f), "nope", "x")
    skills.replace_text(str(f), "line", "x")
    out = capsys.readouterr().out
    assert f.read_text() == before
    assert "not found" in out and "occurs 4 times" in out
