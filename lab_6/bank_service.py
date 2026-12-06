import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List


class AccountTier(Enum):
    STANDARD = "standard"
    PREMIUM = "premium"
    BUSINESS = "business"


class BankError(Exception):
    """Базовое исключение банковского сервиса."""


class InsufficientFundsError(BankError):
    """Недостаточно средств на счёте."""


class AccountFrozenError(BankError):
    """Операция запрещена: счёт заморожен."""


class CurrencyRateProvider:
    """Провайдер актуальных курсов валют (имитация внешнего API)."""

    RATES_TO_RUB: Dict[str, float] = {
        "RUB": 1.0,
        "USD": 92.5,
        "EUR": 100.0,
    }

    def get_rate(self, from_currency: str, to_currency: str) -> float:
        src = from_currency.upper()
        dst = to_currency.upper()
        if src not in self.RATES_TO_RUB or dst not in self.RATES_TO_RUB:
            raise ValueError(f"Неподдерживаемая валютная пара: {src} -> {dst}")
        return round(self.RATES_TO_RUB[src] / self.RATES_TO_RUB[dst], 6)


@dataclass
class Transaction:
    tx_type: str
    amount: float
    currency: str
    description: str


@dataclass
class BankAccount:
    account_id: str
    owner: str
    currency: str = "RUB"
    tier: AccountTier = AccountTier.STANDARD
    balance: float = 0.0
    is_frozen: bool = False
    history: List[Transaction] = field(default_factory=list)

    def _ensure_active(self) -> None:
        if self.is_frozen:
            raise AccountFrozenError(f"Счёт {self.account_id} заморожен")

    def deposit(self, amount: float, description: str = "Пополнение счёта") -> float:
        self._ensure_active()
        if amount <= 0:
            raise ValueError("Сумма пополнения должна быть положительной")
        self.balance = round(self.balance + amount, 2)
        self.history.append(Transaction("DEPOSIT", amount, self.currency, description))
        return self.balance

    def withdraw(self, amount: float, description: str = "Снятие средств") -> float:
        self._ensure_active()
        if amount <= 0:
            raise ValueError("Сумма снятия должна быть положительной")
        if amount > self.balance:
            raise InsufficientFundsError(
                f"Недостаточно средств: запрошено {amount}, доступно {self.balance}"
            )
        self.balance = round(self.balance - amount, 2)
        self.history.append(Transaction("WITHDRAW", amount, self.currency, description))
        return self.balance


class BankService:
    FEE_RATES: Dict[AccountTier, float] = {
        AccountTier.STANDARD: 0.015,
        AccountTier.PREMIUM: 0.005,
        AccountTier.BUSINESS: 0.01,
    }

    def __init__(self, rate_provider: CurrencyRateProvider | None = None) -> None:
        self.accounts: Dict[str, BankAccount] = {}
        self.rate_provider = rate_provider or CurrencyRateProvider()

    def create_account(
        self,
        account_id: str,
        owner: str,
        currency: str = "RUB",
        tier: AccountTier = AccountTier.STANDARD,
        initial_balance: float = 0.0,
    ) -> BankAccount:
        if not account_id.strip() or not owner.strip():
            raise ValueError("Идентификатор счёта и имя владельца не могут быть пустыми")
        if account_id in self.accounts:
            raise ValueError(f"Счёт {account_id} уже существует")
        if initial_balance < 0:
            raise ValueError("Начальный баланс не может быть отрицательным")

        account = BankAccount(
            account_id=account_id,
            owner=owner,
            currency=currency.upper(),
            tier=tier,
            balance=round(initial_balance, 2),
        )
        if initial_balance > 0:
            account.history.append(
                Transaction("INIT", round(initial_balance, 2), account.currency, "Открытие счёта")
            )
        self.accounts[account_id] = account
        return account

    def get_account(self, account_id: str) -> BankAccount:
        if account_id not in self.accounts:
            raise KeyError(f"Счёт {account_id} не найден")
        return self.accounts[account_id]

    def calculate_transfer_fee(self, tier: AccountTier, amount: float) -> float:
        if amount <= 0:
            raise ValueError("Сумма перевода должна быть положительной")
        rate = self.FEE_RATES[tier]
        return round(amount * rate, 2)

    def transfer(self, from_id: str, to_id: str, amount: float) -> float:
        if from_id == to_id:
            raise ValueError("Нельзя выполнить перевод на тот же самый счёт")
        source = self.get_account(from_id)
        target = self.get_account(to_id)
        source._ensure_active()
        target._ensure_active()

        fee = self.calculate_transfer_fee(source.tier, amount)
        total_debit = round(amount + fee, 2)
        if total_debit > source.balance:
            raise InsufficientFundsError(
                f"Недостаточно средств с учётом комиссии {fee}: требуется {total_debit}"
            )

        converted_amount = amount
        if source.currency != target.currency:
            rate = self.rate_provider.get_rate(source.currency, target.currency)
            converted_amount = round(amount * rate, 2)

        source.withdraw(total_debit, f"Перевод на {to_id} (комиссия {fee})")
        target.deposit(converted_amount, f"Перевод от {from_id}")
        return converted_amount

    def export_statement(self, account_id: str, output_path: Path) -> Path:
        account = self.get_account(account_id)
        payload = {
            "account_id": account.account_id,
            "owner": account.owner,
            "currency": account.currency,
            "tier": account.tier.value,
            "balance": account.balance,
            "transactions": [
                {
                    "type": tx.tx_type,
                    "amount": tx.amount,
                    "currency": tx.currency,
                    "description": tx.description,
                }
                for tx in account.history
            ],
        }
        output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return output_path
