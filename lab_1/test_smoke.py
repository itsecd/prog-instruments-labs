import ast
from pathlib import Path


def test_main_exists():
    path = Path(__file__).parent / "main.py"
    assert path.exists(), "lab_1/main.py должен существовать"


def test_main_parses():
    path = Path(__file__).parent / "main.py"
    source = path.read_text(encoding="utf-8")
    ast.parse(source)
