"""Запуск диагностики связи несколько раз подряд."""

from telemetry import TelemetryDiagnostics

ATTEMPTS = 5


def run_check(diagnostics):
    """Запускает одну проверку связи и возвращает True, если она удалась."""
    try:
        diagnostics.check_transmission()
    except Exception as error:
        print(f"Check failed: {error}")
        return False
    print("Check passed")
    return True


def main():
    """Выполняет несколько проверок и выводит итог."""
    diagnostics = TelemetryDiagnostics()
    passed = 0
    for number in range(1, ATTEMPTS + 1):
        print(f"Check {number} of {ATTEMPTS}")
        if run_check(diagnostics):
            passed += 1
    print(f"Passed {passed} of {ATTEMPTS}")


if __name__ == "__main__":
    main()