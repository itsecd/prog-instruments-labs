"""Employee management & payroll system configured via layered YAML (OmegaConf).

Refactored from ArjanCodes/2021-code-smells/after.py so that vacation policy,
compensation defaults, currency, tax rate, logging, and demo seed roster all
come from layered YAML configuration files instead of hardcoded constants.
"""

from __future__ import annotations

import argparse
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path

from config_loader import (
    SUPPORTED_ENVS,
    AppConfig,
    EmployeeSeedConfig,
    load_config,
    render_yaml,
)

logger = logging.getLogger("employees")


class VacationDaysShortageError(Exception):
    """Raised when an employee does not have enough vacation days left."""

    def __init__(self, requested_days: int, remaining_days: int, message: str) -> None:
        self.requested_days = requested_days
        self.remaining_days = remaining_days
        self.message = message
        super().__init__(message)


class Role(Enum):
    """Employee roles."""

    PRESIDENT = auto()
    VICEPRESIDENT = auto()
    MANAGER = auto()
    LEAD = auto()
    WORKER = auto()
    INTERN = auto()


@dataclass
class Employee(ABC):
    """Basic representation of an employee at the company."""

    name: str
    role: Role
    vacation_days: int
    fixed_payout_days: int = 5
    allow_payout: bool = True

    @abstractmethod
    def gross_pay(self) -> float:
        """Return gross payout amount before taxes."""

    def net_pay(self, tax_rate: float) -> float:
        """Return net payout amount after applying ``tax_rate``."""
        return round(self.gross_pay() * (1.0 - tax_rate), 2)

    def pay(self, currency: str = "USD", tax_rate: float = 0.0) -> float:
        """Calculate and report employee payout using config currency & tax rate."""
        net = self.net_pay(tax_rate)
        logger.info(
            "Paying %s (%s): gross=%.2f %s, tax=%.0f%%, net=%.2f %s",
            self.name,
            self.role.name,
            self.gross_pay(),
            currency,
            tax_rate * 100,
            net,
            currency,
        )
        return net

    def take_a_holiday(self) -> None:
        """Consume one vacation day."""
        if self.vacation_days < 1:
            raise VacationDaysShortageError(
                requested_days=1,
                remaining_days=self.vacation_days,
                message="You don't have any holidays left.",
            )
        self.vacation_days -= 1
        logger.info(
            "%s took a holiday. Remaining vacation days: %d",
            self.name,
            self.vacation_days,
        )

    def payout_a_holiday(self) -> None:
        """Pay out unused vacation days according to company policy."""
        if not self.allow_payout:
            raise PermissionError("Holiday payout is disabled by current policy.")
        if self.vacation_days < self.fixed_payout_days:
            raise VacationDaysShortageError(
                requested_days=self.fixed_payout_days,
                remaining_days=self.vacation_days,
                message="Not enough holidays left for a payout.",
            )
        self.vacation_days -= self.fixed_payout_days
        logger.info(
            "%s paid out %d vacation days. Remaining: %d",
            self.name,
            self.fixed_payout_days,
            self.vacation_days,
        )


@dataclass
class HourlyEmployee(Employee):
    """Employee paid based on hourly rate and hours worked."""

    hourly_rate: float = 50.0
    hours_worked: int = 10

    def gross_pay(self) -> float:
        return self.hourly_rate * self.hours_worked


@dataclass
class SalariedEmployee(Employee):
    """Employee paid a fixed monthly salary."""

    monthly_salary: float = 5000.0

    def gross_pay(self) -> float:
        return self.monthly_salary


class Company:
    """Company holding employees and applying the resolved ``AppConfig``."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.employees: list[Employee] = []
        for seed in config.seed_employees:
            self.add_employee(self._build_from_seed(seed))

    def _build_from_seed(self, seed: EmployeeSeedConfig) -> Employee:
        role = Role[seed.role.upper()]
        vacation_days = (
            seed.vacation_days
            if seed.vacation_days is not None
            else self.config.vacation.default_days
        )
        if seed.kind == "hourly":
            return HourlyEmployee(
                name=seed.name,
                role=role,
                vacation_days=vacation_days,
                fixed_payout_days=self.config.vacation.fixed_payout_days,
                allow_payout=self.config.vacation.allow_payout,
                hourly_rate=(
                    seed.hourly_rate
                    if seed.hourly_rate is not None
                    else self.config.compensation.default_hourly_rate
                ),
                hours_worked=(
                    seed.hours_worked
                    if seed.hours_worked is not None
                    else self.config.compensation.default_hours_worked
                ),
            )
        if seed.kind == "salaried":
            return SalariedEmployee(
                name=seed.name,
                role=role,
                vacation_days=vacation_days,
                fixed_payout_days=self.config.vacation.fixed_payout_days,
                allow_payout=self.config.vacation.allow_payout,
                monthly_salary=(
                    seed.monthly_salary
                    if seed.monthly_salary is not None
                    else self.config.compensation.default_monthly_salary
                ),
            )
        raise ValueError(f"Unsupported employee kind: {seed.kind}")

    def add_employee(self, employee: Employee) -> None:
        """Register an employee in the company."""
        self.employees.append(employee)

    def find_employees(self, role: Role) -> list[Employee]:
        """Return all employees with the specified role."""
        return [employee for employee in self.employees if employee.role is role]

    def pay_all(self) -> list[float]:
        """Pay every employee using configured currency and tax rate."""
        return [
            employee.pay(
                currency=self.config.compensation.currency,
                tax_rate=self.config.compensation.tax_rate,
            )
            for employee in self.employees
        ]


def configure_logging(cfg: AppConfig) -> None:
    """Configure stdlib logging from the resolved config."""
    level = getattr(logging, cfg.logging.level.upper(), logging.INFO)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if cfg.logging.log_to_file:
        log_path = Path(cfg.logging.file_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
    logging.basicConfig(
        level=level,
        format="%(levelname)-7s | %(name)s | %(message)s",
        handlers=handlers,
        force=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Employee payroll system configured via OmegaConf YAML layers."
    )
    parser.add_argument(
        "--env",
        choices=SUPPORTED_ENVS,
        default="dev",
        help="Configuration environment layer (default: dev).",
    )
    parser.add_argument(
        "--local-config",
        type=Path,
        default=None,
        help="Optional path to a local YAML override file.",
    )
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="CLI dotlist overrides, e.g. compensation.tax_rate=0.15",
    )
    parser.add_argument(
        "--show-config",
        action="store_true",
        help="Print the final resolved YAML configuration.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(
        env=args.env,
        local_config=args.local_config,
        overrides=args.override,
    )
    configure_logging(cfg)

    if args.show_config:
        print("=== Resolved configuration ===")
        print(render_yaml(cfg))

    company = Company(cfg)
    print(
        f"Company: {cfg.company.name} | env={cfg.company.environment} | "
        f"employees={len(company.employees)} | "
        f"currency={cfg.compensation.currency} | tax={cfg.compensation.tax_rate:.0%}"
    )
    if company.employees:
        company.pay_all()
        company.employees[0].take_a_holiday()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
