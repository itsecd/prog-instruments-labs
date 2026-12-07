from err_project import Calculator, add, average, divide


def test_add():
    assert add(2, 3) == 5


def test_divide():
    assert divide(10, 2) == 5
    assert divide(1, 0) is None


def test_average():
    assert average([1, 2, 3]) == 2


def test_calculator():
    c = Calculator()
    assert c.compute("add", 2, 3) == 5
