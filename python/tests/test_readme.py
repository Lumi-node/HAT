"""The Python example in README.md runs and prints the output shown under it."""

import contextlib
import io
import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[2] / "README.md"


def _example_and_output():
    text = README.read_text(encoding="utf-8")
    match = re.search(r"```python\n(.*?)```.*?```text\n(.*?)```", text, re.S)
    assert match, "README.md has no python block followed by a text block"
    return match.group(1), match.group(2)


@pytest.mark.skipif(not README.exists(), reason="README.md is not beside the tests")
def test_readme_example_prints_documented_output():
    code, expected = _example_and_output()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, str(README), "exec"), {"__name__": "__readme__"})
    assert out.getvalue() == expected
