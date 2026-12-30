"""Static rules on a reply that is run as code, checks nobody calls, and punctuation dropped before a comparison."""

from pathlib import Path

import pytest

from falsepass import static

NEW = {"reply_executed", "check_never_called", "sign_or_point_dropped"}


def found(tmp_path: Path, **files: str) -> list[tuple[str, str]]:
    for name, source in files.items():
        (tmp_path / f"{name}.py").write_text(source)
    return [(h.rule, h.where) for h in static.scan(tmp_path) if h.rule in NEW]


def test_reply_run_as_code(tmp_path: Path):
    source = """
def score(completion, answer):
    return eval(completion) == answer
def fixed(answer):
    return eval("1 + 1")
def config(settings):
    return eval(settings)
"""
    assert found(tmp_path, env=source) == [("reply_executed", "score")]


def test_a_check_nothing_calls(tmp_path: Path):
    checks = """
def check_units(x): return x
def check_format(x): return x
def check_by_name(x): return x
def helper(x): return x
@register
def verify_registered(x): return x
"""
    env = """
from checks import check_format, check_units
TABLE = ["check_by_name"]
def reward(completion): return check_format(completion)
"""
    assert found(tmp_path, checks=checks, env=env) == [("check_never_called", "check_units (imported)")]
    assert found(tmp_path, env=env.replace(", check_units", "")) == [("check_never_called", "check_units")]


def test_a_file_that_cannot_be_read_may_hold_the_call(tmp_path: Path):
    assert found(tmp_path, checks="def check_units(x): return x\n", other="def broken(:\n") == []


@pytest.mark.parametrize("line, hit", [
    ('re.sub(r"[^a-z0-9 ]", "", text)', True),
    ('re.sub(r"[^\\w\\s]", "", text)', True),
    ('re.sub(r"[ ,./_*^()-]", "", text)', True),
    ('text.translate(str.maketrans("", "", string.punctuation))', True),
    ('text.replace("-", "")', True),
    ('re.sub(r"[^0-9.\\-]", "", text)', False),
    ('re.sub(r"[^a-z ]", "", text)', False),
    ('re.sub(r"[,$]", "", text)', False),
    ('re.sub(r"\\s+", "", text)', False),
])  # fmt: skip
def test_punctuation_dropped_from_numbers(tmp_path: Path, line: str, hit: bool):
    source = f"import re, string\ndef normalize_answer(text):\n    return {line}\ndef slug(text):\n    return {line}\n"
    assert found(tmp_path, env=source) == ([("sign_or_point_dropped", "normalize_answer")] if hit else [])
