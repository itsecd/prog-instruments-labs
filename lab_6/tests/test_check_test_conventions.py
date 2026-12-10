import ast
import pytest
from unittest.mock import patch
from scripts.check_test_conventions import _check, check_file, main

@pytest.mark.parametrize(
    "func_name, expected_errors",
    [
        ("test_when_something_happens", 0),
        ("test_when_", 1),               # имя слишком короткое
        ("test_something", 1),           # нет префикса test_when_
    ],
)
def test_when_validating_function_name(func_name, expected_errors):
    fn = ast.FunctionDef(name=func_name, args=ast.arguments(), body=[], decorator_list=[])
    errors = []
    _check(fn, "dummy.py", errors)
    # ошибки могут быть также из-за отсутствия DSL, поэтому фильтруем только по имени
    name_errors = [e for e in errors if "must be named test_when_" in e]
    assert len(name_errors) == expected_errors


@pytest.mark.parametrize(
    "body_nodes, expected_missing",
    [
        ([ast.Expr(ast.Call(ast.Name("given", ast.Load()), [], []))], {"when", "then"}),
        ([ast.Expr(ast.Call(ast.Name("given", ast.Load()), [], [])),
          ast.Expr(ast.Call(ast.Name("when", ast.Load()), [], []))], {"then"}),
        ([ast.Expr(ast.Call(ast.Name("given", ast.Load()), [], [])),
          ast.Expr(ast.Call(ast.Name("when", ast.Load()), [], [])),
          ast.Expr(ast.Call(ast.Name("then", ast.Load()), [], []))], set()),
    ],
)
def test_when_checking_dsl_usage(body_nodes, expected_missing):
    fn = ast.FunctionDef(
        name="test_when_example",
        args=ast.arguments(),
        body=body_nodes,
        decorator_list=[],
    )
    errors = []
    _check(fn, "dummy.py", errors)
    missing = {dsl for dsl in ("given", "when", "then") if f"must use `{dsl}.`" in " ".join(errors)}
    assert missing == expected_missing

def test_when_bare_assert_is_present():
    fn = ast.FunctionDef(
        name="test_when_bare",
        args=ast.arguments(),
        body=[ast.Assert(test=ast.Constant(True), msg=None)],
        decorator_list=[],
    )
    errors = []
    _check(fn, "dummy.py", errors)
    assert any("assert through the `then` DSL" in e for e in errors)

def test_when_mock_assert_is_present():
    # создаём вызов вида mock_obj.assert_called_once()
    call_node = ast.Call(
        func=ast.Attribute(value=ast.Name("mock_obj", ast.Load()), attr="assert_called_once", ctx=ast.Load()),
        args=[],
        keywords=[],
    )
    fn = ast.FunctionDef(
        name="test_when_mock",
        args=ast.arguments(),
        body=[ast.Expr(value=call_node)],
        decorator_list=[],
    )
    errors = []
    _check(fn, "dummy.py", errors)
    assert any("assert through `then`" in e for e in errors)

def test_when_check_file_returns_errors_for_invalid_test(tmp_path):
    test_file = tmp_path / "test_sample.py"
    test_file.write_text(
        "def test_bad_name():\n"
        "    assert True\n",
        encoding="utf-8",
    )
    errors = check_file(str(test_file))
    assert len(errors) >= 2  # минимум: неправильное имя + голый assert
    assert any("must be named test_when_" in e for e in errors)
    assert any("assert through the `then` DSL" in e for e in errors)

def test_when_check_file_accepts_valid_test(tmp_path):
    test_file = tmp_path / "test_valid.py"
    test_file.write_text(
        "def test_when_something():\n"
        "    given.some_setup()\n"
        "    when.action()\n"
        "    then.result()\n",
        encoding="utf-8",
    )
    errors = check_file(str(test_file))
    assert errors == []

from unittest.mock import patch
from scripts.check_test_conventions import main

def test_when_main_aggregates_errors():
    fake_errors = ["error1", "error2"]
    with patch("scripts.check_test_conventions.check_file", return_value=fake_errors) as mock_check:
        exit_code = main(["file1.py", "file2.py"])
        assert exit_code == 1
        assert mock_check.call_count == 2
        mock_check.assert_any_call("file1.py")
        mock_check.assert_any_call("file2.py")

def test_when_main_returns_zero_when_no_errors():
    with patch("scripts.check_test_conventions.check_file", return_value=[]):
        exit_code = main(["clean.py"])
        assert exit_code == 0
