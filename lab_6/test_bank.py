import sqlite3
from unittest.mock import patch
import pytest
from bank import Bank


@pytest.fixture
def bank_instance(tmp_path):
    db_file = tmp_path / "test_database.db"
    conn = sqlite3.connect(str(db_file))
    cur = conn.cursor()
    cur.execute('''
        CREATE TABLE "Accounts" (
            "Account_No" INTEGER NOT NULL UNIQUE,
            "Name" text NOT NULL,
            "Gender" text NOT NULL,
            "DOB" datetime NOT NULL,
            "Age" integer NOT NULL,
            "Mobile_No" integer NOT NULL,
            "Balance" real NOT NULL,
            "Pin" integer NOT NULL,
            PRIMARY KEY("Account_No" AUTOINCREMENT)
        )
    ''')
    cur.execute('''
        INSERT INTO Accounts (Name, Gender, DOB, Age, Mobile_No, Balance, Pin)
        VALUES ('Deeshan Sharma', 'Male', '2001-01-04', 25, 9876543210, 1000.0, 1234)
    ''')
    conn.commit()

    bank = Bank.__new__(Bank)
    bank.conn = conn
    bank.cur = cur

    yield bank

    cur.close()
    conn.close()


def test_init_menu_navigation_and_exit(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    inputs = iter(["99", "7"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    with patch("bank.sleep") as mock_sleep, pytest.raises(SystemExit):
        Bank()

    captured = capsys.readouterr().out
    assert "Main Menu" in captured
    assert "Please check your input..." in captured
    assert "Thanks for using our service. Do come again." in captured
    mock_sleep.assert_called_once_with(1)


@pytest.mark.parametrize(
    "menu_choice, method_name",
    [
        ("1", "withdrawl"),
        ("2", "deposit"),
        ("3", "balStatus"),
        ("4", "newAcc"),
        ("5", "seeDetails"),
        ("6", "updateDetails"),
    ],
)
def test_init_menu_dispatches_methods(tmp_path, monkeypatch, menu_choice, method_name):
    monkeypatch.chdir(tmp_path)
    inputs = iter([menu_choice, "7"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    with patch.object(Bank, method_name) as mock_method, patch("bank.sleep"), pytest.raises(SystemExit):
        Bank()

    mock_method.assert_called_once()


@pytest.mark.parametrize(
    "withdraw_amount, expected_balance, expected_msg",
    [
        (400, 600.0, "Remaining funds in your account = 600.0"),
        (1000, 0.0, "Remaining funds in your account = 0.0"),
        (1500, 1000.0, "You Have insufficient Balance in your account please try again..."),
    ],
)
def test_withdrawl_scenarios(bank_instance, monkeypatch, capsys, withdraw_amount, expected_balance, expected_msg):
    inputs = iter(["1", "1234", str(withdraw_amount)])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    bank_instance.withdrawl()

    captured = capsys.readouterr().out
    assert expected_msg in captured

    bank_instance.cur.execute("SELECT Balance FROM Accounts WHERE Account_No = 1")
    assert bank_instance.cur.fetchone()[0] == expected_balance


@pytest.mark.parametrize(
    "pin_attempts, expected_output",
    [
        (["0000", "1234"], "Balance in your account = 1000.0"),
        (["1111", "2222", "3333"], "Incorrect pin trials over please start over."),
    ],
)
def test_pin_verification_attempts(bank_instance, monkeypatch, capsys, pin_attempts, expected_output):
    inputs = iter(["1"] + pin_attempts)
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    bank_instance.balStatus()

    captured = capsys.readouterr().out
    assert expected_output in captured


def test_deposit_success(bank_instance, monkeypatch, capsys):
    inputs = iter(["1", "1234", "550"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    bank_instance.deposit()

    captured = capsys.readouterr().out
    assert "Your updated balance = 1550.0" in captured

    bank_instance.cur.execute("SELECT Balance FROM Accounts WHERE Account_No = 1")
    assert bank_instance.cur.fetchone()[0] == 1550.0


def test_new_account_creation(bank_instance, monkeypatch, capsys):
    inputs = iter([
        "Janya Sharma",
        "Female",
        "2005-07-22",
        "21",
        "9123456780",
        "5000",
        "4321",
    ])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    bank_instance.newAcc()

    captured = capsys.readouterr().out
    assert "Your account is successfully created." in captured
    assert "Your account number is 2." in captured

    bank_instance.cur.execute("SELECT Name, Gender, Balance, Pin FROM Accounts WHERE Account_No = 2")
    assert bank_instance.cur.fetchone() == ("Janya Sharma", "Female", 5000.0, 4321)


def test_see_details(bank_instance, monkeypatch, capsys):
    inputs = iter(["1", "1234"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    bank_instance.seeDetails()

    captured = capsys.readouterr().out
    assert "Name = Deeshan Sharma" in captured
    assert "Mobile_No = 9876543210" in captured
    assert "Balance = 1000.0" in captured


def test_update_details_integer_field(bank_instance, monkeypatch, capsys):
    inputs = iter(["1", "1234", "Age", "30"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    bank_instance.updateDetails()

    captured = capsys.readouterr().out
    assert "Record Successfully Updated..!" in captured

    bank_instance.cur.execute("SELECT Age FROM Accounts WHERE Account_No = 1")
    assert bank_instance.cur.fetchone()[0] == 30


@pytest.mark.parametrize(
    "method_name",
    ["withdrawl", "deposit", "balStatus", "seeDetails", "updateDetails"],
)
def test_non_existent_account(bank_instance, monkeypatch, capsys, method_name):
    monkeypatch.setattr("builtins.input", lambda _: "999")

    getattr(bank_instance, method_name)()

    captured = capsys.readouterr().out
    assert "No Record Found in Our Database. Please Try Again...!" in captured
