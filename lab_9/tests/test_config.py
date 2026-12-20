"""Tests for layered OmegaConf YAML configuration and payroll behavior (Lab 9)."""

from __future__ import annotations

from pathlib import Path

import pytest
from omegaconf.errors import ConfigKeyError

from config_loader import load_config, render_yaml
from employees import Company, Role, SalariedEmployee, VacationDaysShortageError, main


def test_dev_config_merges_base_and_dev_layers() -> None:
    cfg = load_config(env="dev")
    assert cfg.company.environment == "dev"
    assert cfg.company.debug is True
    assert cfg.logging.level == "DEBUG"
    assert cfg.compensation.currency == "USD"  # inherited from base.yaml
    assert cfg.compensation.default_hourly_rate == 60.0  # overridden in dev.yaml
    assert cfg.vacation.default_days == 25  # inherited from base.yaml
    assert len(cfg.seed_employees) == 3


def test_prod_config_uses_env_interpolation_and_strict_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COMPANY_NAME", "MegaCorp LLC")
    cfg = load_config(env="prod")
    assert cfg.company.name == "MegaCorp LLC"
    assert cfg.company.environment == "prod"
    assert cfg.company.debug is False
    assert cfg.vacation.default_days == 28
    assert cfg.vacation.allow_payout is False
    assert cfg.compensation.currency == "RUB"
    assert cfg.compensation.tax_rate == pytest.approx(0.13)
    assert cfg.seed_employees == []


def test_local_override_and_cli_dotlist_precedence(tmp_path: Path) -> None:
    local_yaml = tmp_path / "local.yaml"
    local_yaml.write_text(
        "compensation:\n  currency: EUR\n  tax_rate: 0.10\n",
        encoding="utf-8",
    )
    cfg = load_config(
        env="dev",
        local_config=local_yaml,
        overrides=["compensation.tax_rate=0.20", "company.name=OverrideCo"],
    )
    assert cfg.compensation.currency == "EUR"  # from local.yaml
    assert cfg.compensation.tax_rate == pytest.approx(0.20)  # CLI beats local
    assert cfg.company.name == "OverrideCo"
    assert "OverrideCo" in render_yaml(cfg)


def test_unknown_config_key_rejected_by_structured_schema(tmp_path: Path) -> None:
    bad_local = tmp_path / "bad.yaml"
    bad_local.write_text("company:\n  non_existent_flag: true\n", encoding="utf-8")
    with pytest.raises(ConfigKeyError):
        load_config(env="dev", local_config=bad_local)


def test_unsupported_environment_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unsupported environment"):
        load_config(env="staging")


def test_company_payroll_and_vacation_policy_follow_config() -> None:
    dev_company = Company(load_config(env="dev"))
    assert len(dev_company.find_employees(Role.MANAGER)) == 1
    payouts = dev_company.pay_all()
    # Louis: 5500, Brenda: 85 * 12 = 1020, Tim: 60 * 10 = 600
    assert payouts == [5500.0, 1020.0, 600.0]

    prod_cfg = load_config(env="prod")
    prod_company = Company(prod_cfg)
    worker = SalariedEmployee(
        name="Ivan",
        role=Role.WORKER,
        vacation_days=prod_cfg.vacation.default_days,
        fixed_payout_days=prod_cfg.vacation.fixed_payout_days,
        allow_payout=prod_cfg.vacation.allow_payout,
        monthly_salary=100_000.0,
    )
    prod_company.add_employee(worker)
    assert prod_company.pay_all() == [87_000.0]  # 13% tax applied from prod.yaml
    with pytest.raises(PermissionError, match="disabled"):
        worker.payout_a_holiday()

    worker.vacation_days = 0
    with pytest.raises(VacationDaysShortageError):
        worker.take_a_holiday()


def test_cli_show_config(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(
        ["--env", "prod", "--show-config", "--override", "compensation.tax_rate=0.15"]
    )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Resolved configuration" in out
    assert "tax_rate: 0.15" in out
