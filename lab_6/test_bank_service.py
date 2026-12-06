import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from bank_service import (  # noqa: E402
    AccountFrozenError,
    AccountTier,
    BankService,
    CurrencyRateProvider,
    InsufficientFundsError,
)


@pytest.fixture
def bank() -> BankService:
    service = BankService()
    service.create_account("ACC-1", "Alice", "RUB", AccountTier.STANDARD, initial_balance=10000.0)
    service.create_account("ACC-2", "Bob", "RUB", AccountTier.PREMIUM, initial_balance=2000.0)
    return service


def test_create_account_and_duplicate_validation(bank: BankService) -> None:
    acc = bank.create_account("ACC-3", "Charlie", "usd", AccountTier.BUSINESS, initial_balance=500.0)
    assert acc.currency == "USD"
    assert acc.balance == 500.0
    assert len(acc.history) == 1

    with pytest.raises(ValueError, match="уже существует"):
        bank.create_account("ACC-1", "Duplicate")

    with pytest.raises(ValueError, match="не могут быть пустыми"):
        bank.create_account("  ", "Nobody")

    with pytest.raises(ValueError, match="отрицательным"):
        bank.create_account("ACC-4", "Negative", initial_balance=-10.0)


def test_deposit_and_withdraw_flow(bank: BankService) -> None:
    acc = bank.get_account("ACC-1")
    assert acc.deposit(2500.50) == 12500.50
    assert acc.withdraw(500.50) == 12000.00
    assert len(acc.history) == 3

    with pytest.raises(ValueError, match="положительной"):
        acc.deposit(0)

    with pytest.raises(ValueError, match="положительной"):
        acc.withdraw(-100)

    with pytest.raises(InsufficientFundsError):
        acc.withdraw(999999.0)


def test_frozen_account_blocks_operations(bank: BankService) -> None:
    acc = bank.get_account("ACC-1")
    acc.is_frozen = True

    with pytest.raises(AccountFrozenError):
        acc.deposit(100.0)

    with pytest.raises(AccountFrozenError):
        acc.withdraw(100.0)

    with pytest.raises(AccountFrozenError):
        bank.transfer("ACC-1", "ACC-2", 500.0)


def test_same_currency_transfer_applies_tier_fee(bank: BankService) -> None:
    # STANDARD tier fee = 1.5%: 1000 + 15 = 1015 RUB
    received = bank.transfer("ACC-1", "ACC-2", 1000.0)
    assert received == 1000.0
    assert bank.get_account("ACC-1").balance == 8985.0
    assert bank.get_account("ACC-2").balance == 3000.0


def test_transfer_validation_and_missing_accounts(bank: BankService) -> None:
    with pytest.raises(ValueError, match="тот же самый счёт"):
        bank.transfer("ACC-1", "ACC-1", 100.0)

    with pytest.raises(KeyError, match="не найден"):
        bank.get_account("UNKNOWN")

    with pytest.raises(InsufficientFundsError, match="комиссии"):
        bank.transfer("ACC-2", "ACC-1", 1995.0)


@pytest.mark.parametrize(
    ("tier", "amount", "expected_fee"),
    [
        (AccountTier.STANDARD, 1000.0, 15.0),
        (AccountTier.PREMIUM, 1000.0, 5.0),
        (AccountTier.BUSINESS, 1000.0, 10.0),
        (AccountTier.STANDARD, 250.50, 3.76),
    ],
)
def test_calculate_transfer_fee_parametrized(
    bank: BankService, tier: AccountTier, amount: float, expected_fee: float
) -> None:
    assert bank.calculate_transfer_fee(tier, amount) == expected_fee


@pytest.mark.parametrize(
    ("from_curr", "to_curr", "expected_rate"),
    [
        ("USD", "RUB", 92.5),
        ("EUR", "RUB", 100.0),
        ("RUB", "EUR", 0.01),
    ],
)
def test_currency_rate_provider_parametrized(
    from_curr: str, to_curr: str, expected_rate: float
) -> None:
    provider = CurrencyRateProvider()
    assert provider.get_rate(from_curr, to_curr) == expected_rate

    with pytest.raises(ValueError, match="Неподдерживаемая"):
        provider.get_rate("GBP", "RUB")


def test_cross_currency_transfer_with_mock_provider() -> None:
    mock_provider = MagicMock(spec=CurrencyRateProvider)
    mock_provider.get_rate.return_value = 0.011

    service = BankService(rate_provider=mock_provider)
    service.create_account("RUB-ACC", "Ivan", "RUB", AccountTier.PREMIUM, initial_balance=10000.0)
    service.create_account("USD-ACC", "Ivan USD", "USD", AccountTier.PREMIUM, initial_balance=50.0)

    # 5000 RUB * 0.011 = 55.0 USD; fee 0.5% = 25 RUB -> total debit 5025 RUB
    credited = service.transfer("RUB-ACC", "USD-ACC", 5000.0)

    mock_provider.get_rate.assert_called_once_with("RUB", "USD")
    assert credited == 55.0
    assert service.get_account("RUB-ACC").balance == 4975.0
    assert service.get_account("USD-ACC").balance == 105.0


def test_export_statement_with_tmp_path(bank: BankService, tmp_path: Path) -> None:
    bank.transfer("ACC-1", "ACC-2", 500.0)
    report_file = tmp_path / "statement.json"

    saved_path = bank.export_statement("ACC-1", report_file)
    assert saved_path.exists()

    data = json.loads(saved_path.read_text(encoding="utf-8"))
    assert data["account_id"] == "ACC-1"
    assert data["owner"] == "Alice"
    assert data["balance"] == 9492.5
    assert len(data["transactions"]) == 2
