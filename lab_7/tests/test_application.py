import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

try:
    import PyQt5
except ImportError:
    qt_package = ModuleType("PyQt5")
    qt_package.__path__ = []
    qt_core = ModuleType("PyQt5.QtCore")
    qt_widgets = ModuleType("PyQt5.QtWidgets")
    qt_gui = ModuleType("PyQt5.QtGui")

    qt_core.QObject = type("QObject", (), {})
    qt_core.pyqtSignal = lambda *_args: None
    qt_core.pyqtSlot = lambda *_args: lambda function: function
    qt_widgets.QMainWindow = type("QMainWindow", (), {})
    qt_gui.QCloseEvent = type("QCloseEvent", (), {})

    qt_package.QtCore = qt_core
    qt_package.QtWidgets = qt_widgets
    qt_package.QtGui = qt_gui
    sys.modules.update(
        {
            "PyQt5": qt_package,
            "PyQt5.QtCore": qt_core,
            "PyQt5.QtWidgets": qt_widgets,
            "PyQt5.QtGui": qt_gui,
        }
    )

import application as app


@pytest.fixture
def key_paths(tmp_path: Path) -> dict[str, str]:
    """
    Создаёт пути для тестирования сценариев криптосистемы
    :param tmp_path: Временный каталог для тестовых файлов
    :return: Словарь путей к ключам и файлам
    """
    return {
        "private_key": str(tmp_path / "private.pem"),
        "public_key": str(tmp_path / "public.pem"),
        "symmetric_key_encrypted": str(tmp_path / "wrapped.bin"),
        "initial_file": str(tmp_path / "initial.txt"),
        "encrypted_file": str(tmp_path / "encrypted.bin"),
        "decrypted_file": str(tmp_path / "decrypted.txt"),
    }


@pytest.fixture
def crypto_mocks(monkeypatch: pytest.MonkeyPatch) -> dict[str, Mock]:
    """
    Заменяет криптографические зависимости тестовыми моками
    :param monkeypatch: Фикстура для подмены функций приложения
    :return: Словарь моков криптографических операций
    """
    private_key = object()
    public_key = object()
    operations = {
        "generate_seed_key": Mock(return_value=b"s" * 16),
        "generate_rsa_keys": Mock(
            return_value=(private_key, public_key)
        ),
        "serialize_rsa_private_key": Mock(return_value=True),
        "serialize_rsa_public_key": Mock(return_value=True),
        "encrypt_symmetric_key_rsa": Mock(return_value=b"wrapped"),
        "save_bytes_to_file": Mock(return_value=True),
        "deserialize_rsa_private_key": Mock(return_value=private_key),
        "load_bytes_from_file": Mock(return_value=b"wrapped"),
        "decrypt_symmetric_key_rsa": Mock(return_value=b"s" * 16),
        "encrypt_file_seed": Mock(return_value=True),
        "decrypt_file_seed": Mock(return_value=True),
    }

    for name, operation in operations.items():
        monkeypatch.setattr(app, name, operation)

    return operations


def _fake_gui() -> SimpleNamespace:
    """
    Создаёт заглушку интерфейса без открытия окон PyQt5
    :return: Тестовый объект с полями и методами интерфейса
    """
    fake = SimpleNamespace(
        log_text_edit=Mock(),
        statusBar=Mock(),
        tabs=Mock(),
        execute_scenario=Mock(return_value=True),
        settings={},
    )
    fields = (
        "gen_sym_key_enc_path",
        "gen_pub_key_path",
        "gen_priv_key_path",
        "enc_initial_file_path",
        "enc_private_key_path",
        "enc_sym_key_enc_path",
        "enc_encrypted_file_path",
        "dec_encrypted_file_path",
        "dec_private_key_path",
        "dec_sym_key_enc_path",
        "dec_decrypted_file_path",
    )

    for name in fields:
        field = Mock()
        field.text.return_value = f"test/{name}.dat"
        setattr(fake, name, field)

    return fake


@pytest.fixture
def message_boxes(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """
    Подменяет диалоговые окна сообщениями-моками
    :param monkeypatch: Фикстура для подмены объектов PyQt5
    :return: Заглушка для информационных и ошибочных сообщений
    """
    boxes = SimpleNamespace(
        information=Mock(),
        warning=Mock(),
        critical=Mock(),
    )
    monkeypatch.setattr(
        app.QtWidgets, "QMessageBox", boxes, raising=False
    )
    return boxes


def test_generate_keys_success(
    key_paths: dict[str, str],
    crypto_mocks: dict[str, Mock],
) -> None:
    """
    Проверяет взаимодействие зависимостей при генерации ключей
    :param key_paths: Пути к файлам ключей
    :param crypto_mocks: Моки криптографических операций
    """
    assert app.generate_keys(key_paths) is True

    private_key, public_key = crypto_mocks[
        "generate_rsa_keys"
    ].return_value
    crypto_mocks["generate_seed_key"].assert_called_once_with()
    crypto_mocks["generate_rsa_keys"].assert_called_once_with()
    crypto_mocks["serialize_rsa_private_key"].assert_called_once_with(
        private_key, key_paths["private_key"]
    )
    crypto_mocks["serialize_rsa_public_key"].assert_called_once_with(
        public_key, key_paths["public_key"]
    )
    crypto_mocks["encrypt_symmetric_key_rsa"].assert_called_once_with(
        b"s" * 16, public_key
    )
    crypto_mocks["save_bytes_to_file"].assert_called_once_with(
        b"wrapped", key_paths["symmetric_key_encrypted"]
    )


@pytest.mark.parametrize(
    "failed_step, failed_result",
    [
        ("serialize_rsa_private_key", False),
        ("serialize_rsa_public_key", False),
        ("encrypt_symmetric_key_rsa", None),
        ("save_bytes_to_file", False),
    ],
)
def test_generate_keys_stops_after_failure(
    key_paths: dict[str, str],
    crypto_mocks: dict[str, Mock],
    failed_step: str,
    failed_result: bool | None,
) -> None:
    """
    Проверяет отказ при сбое одного из этапов генерации
    :param key_paths: Пути к файлам ключей
    :param crypto_mocks: Моки криптографических операций
    :param failed_step: Название операции с ошибкой
    :param failed_result: Результат, имитирующий ошибку
    """
    crypto_mocks[failed_step].return_value = failed_result

    assert app.generate_keys(key_paths) is False

    if failed_step != "save_bytes_to_file":
        crypto_mocks["save_bytes_to_file"].assert_not_called()
    if failed_step == "serialize_rsa_private_key":
        crypto_mocks["serialize_rsa_public_key"].assert_not_called()


def test_encrypt_data_success(
    key_paths: dict[str, str],
    crypto_mocks: dict[str, Mock],
) -> None:
    """
    Проверяет передачу расшифрованного ключа функции SEED
    :param key_paths: Пути к файлам и ключам
    :param crypto_mocks: Моки криптографических операций
    """
    assert app.encrypt_data(key_paths) is True

    crypto_mocks["encrypt_file_seed"].assert_called_once_with(
        key_paths["initial_file"],
        key_paths["encrypted_file"],
        b"s" * 16,
    )


def test_encrypt_data_missing_private_key(
    key_paths: dict[str, str],
    crypto_mocks: dict[str, Mock],
) -> None:
    """
    Проверяет отказ от шифрования при отсутствии RSA-ключа
    :param key_paths: Пути к файлам и ключам
    :param crypto_mocks: Моки криптографических операций
    """
    crypto_mocks["deserialize_rsa_private_key"].return_value = None

    assert app.encrypt_data(key_paths) is False
    crypto_mocks["load_bytes_from_file"].assert_not_called()


@pytest.mark.parametrize("wrapped_key", [None, b""])
def test_encrypt_data_missing_wrapped_key(
    key_paths: dict[str, str],
    crypto_mocks: dict[str, Mock],
    wrapped_key: bytes | None,
) -> None:
    """
    Проверяет отказ при отсутствующем или пустом файле ключа
    :param key_paths: Пути к файлам и ключам
    :param crypto_mocks: Моки криптографических операций
    :param wrapped_key: Тестовое содержимое зашифрованного ключа
    """
    crypto_mocks["load_bytes_from_file"].return_value = wrapped_key

    assert app.encrypt_data(key_paths) is False
    crypto_mocks["decrypt_symmetric_key_rsa"].assert_not_called()


def test_encrypt_data_invalid_seed_key(
    key_paths: dict[str, str],
    crypto_mocks: dict[str, Mock],
) -> None:
    """
    Проверяет отказ при ошибке расшифрования SEED-ключа
    :param key_paths: Пути к файлам и ключам
    :param crypto_mocks: Моки криптографических операций
    """
    crypto_mocks["decrypt_symmetric_key_rsa"].return_value = None

    assert app.encrypt_data(key_paths) is False
    crypto_mocks["encrypt_file_seed"].assert_not_called()


def test_encrypt_data_seed_failure(
    key_paths: dict[str, str],
    crypto_mocks: dict[str, Mock],
) -> None:
    """
    Проверяет передачу ошибки от функции шифрования SEED
    :param key_paths: Пути к файлам и ключам
    :param crypto_mocks: Моки криптографических операций
    """
    crypto_mocks["encrypt_file_seed"].return_value = False

    assert app.encrypt_data(key_paths) is False
    crypto_mocks["encrypt_file_seed"].assert_called_once()


def test_decrypt_data_success(
    key_paths: dict[str, str],
    crypto_mocks: dict[str, Mock],
) -> None:
    """
    Проверяет передачу SEED-ключа функции расшифрования
    :param key_paths: Пути к файлам и ключам
    :param crypto_mocks: Моки криптографических операций
    """
    assert app.decrypt_data(key_paths) is True

    crypto_mocks["decrypt_file_seed"].assert_called_once_with(
        key_paths["encrypted_file"],
        key_paths["decrypted_file"],
        b"s" * 16,
    )


def test_decrypt_data_missing_private_key(
    key_paths: dict[str, str],
    crypto_mocks: dict[str, Mock],
) -> None:
    """
    Проверяет отказ от расшифрования при отсутствии RSA-ключа
    :param key_paths: Пути к файлам и ключам
    :param crypto_mocks: Моки криптографических операций
    """
    crypto_mocks["deserialize_rsa_private_key"].return_value = None

    assert app.decrypt_data(key_paths) is False
    crypto_mocks["load_bytes_from_file"].assert_not_called()


@pytest.mark.parametrize("wrapped_key", [None, b""])
def test_decrypt_data_missing_wrapped_key(
    key_paths: dict[str, str],
    crypto_mocks: dict[str, Mock],
    wrapped_key: bytes | None,
) -> None:
    """
    Проверяет отказ при отсутствующем или пустом файле ключа
    :param key_paths: Пути к файлам и ключам
    :param crypto_mocks: Моки криптографических операций
    :param wrapped_key: Тестовое содержимое зашифрованного ключа
    """
    crypto_mocks["load_bytes_from_file"].return_value = wrapped_key

    assert app.decrypt_data(key_paths) is False
    crypto_mocks["decrypt_symmetric_key_rsa"].assert_not_called()


def test_decrypt_data_invalid_seed_key(
    key_paths: dict[str, str],
    crypto_mocks: dict[str, Mock],
) -> None:
    """
    Проверяет отказ при ошибке расшифрования SEED-ключа
    :param key_paths: Пути к файлам и ключам
    :param crypto_mocks: Моки криптографических операций
    """
    crypto_mocks["decrypt_symmetric_key_rsa"].return_value = None

    assert app.decrypt_data(key_paths) is False
    crypto_mocks["decrypt_file_seed"].assert_not_called()


def test_decrypt_data_seed_failure(
    key_paths: dict[str, str],
    crypto_mocks: dict[str, Mock],
) -> None:
    """
    Проверяет передачу ошибки от функции расшифрования SEED
    :param key_paths: Пути к файлам и ключам
    :param crypto_mocks: Моки криптографических операций
    """
    crypto_mocks["decrypt_file_seed"].return_value = False

    assert app.decrypt_data(key_paths) is False
    crypto_mocks["decrypt_file_seed"].assert_called_once()


@pytest.mark.parametrize("result", [True, False])
def test_execute_scenario_returns_operation_result(
    result: bool,
) -> None:
    """
    Проверяет сохранение результата при выполнении сценария
    :param result: Результат тестовой операции
    """
    operation = Mock(return_value=result)
    paths = {"test": "test.txt"}

    actual = app.HybridCryptoApp.execute_scenario(
        None, "testing", operation, paths
    )

    assert actual is result
    operation.assert_called_once_with(paths)


def test_execute_scenario_handles_exception() -> None:
    """
    Проверяет перехват исключения при выполнении сценария
    """
    operation = Mock(side_effect=RuntimeError("Failure"))

    actual = app.HybridCryptoApp.execute_scenario(
        None, "testing", operation, {}
    )

    assert actual is False
    operation.assert_called_once_with({})


def test_create_initial_file_without_overwrite(tmp_path: Path) -> None:
    """
    Проверяет создание тестового файла и защиту существующих данных
    :param tmp_path: Временный каталог для тестового файла
    """
    path = tmp_path / "nested" / "initial.txt"
    fake = SimpleNamespace(settings={"initial_file": str(path)})

    app.HybridCryptoApp.create_initial_file_if_not_exists(fake)

    contents = path.read_text(encoding="utf-8")
    assert "гибридной криптосистемы" in contents
    assert "Строка 100:" in contents

    path.write_text("user data", encoding="utf-8")
    app.HybridCryptoApp.create_initial_file_if_not_exists(fake)

    assert path.read_text(encoding="utf-8") == "user data"


def test_create_initial_file_without_path(tmp_path: Path) -> None:
    """
    Проверяет отсутствие записи при ненастроенном пути
    :param tmp_path: Временный каталог для проверки отсутствия файлов
    """
    fake = SimpleNamespace(settings={})

    assert app.HybridCryptoApp.create_initial_file_if_not_exists(
        fake
    ) is None
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "method_name, scenario_name, operation_name",
    [
        ("run_scenario_1", "key_generation", "generate_keys"),
        ("run_scenario_2", "encryption", "encrypt_data"),
        ("run_scenario_3", "decryption", "decrypt_data"),
    ],
)
def test_gui_scenario_calls_operation(
    message_boxes: SimpleNamespace,
    method_name: str,
    scenario_name: str,
    operation_name: str,
) -> None:
    """
    Проверяет выбор операции и сообщение об успешном выполнении
    :param message_boxes: Моки диалоговых окон
    :param method_name: Название метода сценария интерфейса
    :param scenario_name: Ожидаемое название сценария
    :param operation_name: Ожидаемая функция выполнения сценария
    """
    fake = _fake_gui()

    getattr(app.HybridCryptoApp, method_name)(fake)

    fake.execute_scenario.assert_called_once()
    arguments = fake.execute_scenario.call_args.args
    assert arguments[0] == scenario_name
    assert arguments[1] is getattr(app, operation_name)
    assert isinstance(arguments[2], dict)
    assert all(arguments[2].values())
    message_boxes.information.assert_called_once()
    message_boxes.warning.assert_not_called()
    message_boxes.critical.assert_not_called()


@pytest.mark.parametrize(
    "method_name, empty_field",
    [
        ("run_scenario_1", "gen_priv_key_path"),
        ("run_scenario_2", "enc_initial_file_path"),
        ("run_scenario_3", "dec_decrypted_file_path"),
    ],
)
def test_gui_scenario_rejects_empty_path(
    message_boxes: SimpleNamespace,
    method_name: str,
    empty_field: str,
) -> None:
    """
    Проверяет отказ от выполнения при пустом пути
    :param message_boxes: Моки диалоговых окон
    :param method_name: Название метода сценария интерфейса
    :param empty_field: Имя поля, оставляемого пустым
    """
    fake = _fake_gui()
    getattr(fake, empty_field).text.return_value = ""

    getattr(app.HybridCryptoApp, method_name)(fake)

    fake.execute_scenario.assert_not_called()
    message_boxes.warning.assert_called_once()
    message_boxes.information.assert_not_called()


@pytest.mark.parametrize(
    "method_name",
    ["run_scenario_1", "run_scenario_2", "run_scenario_3"],
)
def test_gui_scenario_reports_failure(
    message_boxes: SimpleNamespace,
    method_name: str,
) -> None:
    """
    Проверяет сообщение об ошибке выполнения сценария
    :param message_boxes: Моки диалоговых окон
    :param method_name: Название метода сценария интерфейса
    """
    fake = _fake_gui()
    fake.execute_scenario.return_value = False

    getattr(app.HybridCryptoApp, method_name)(fake)

    message_boxes.critical.assert_called_once()
    message_boxes.information.assert_not_called()


def test_load_app_settings_populates_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Проверяет заполнение полей интерфейса из настроек
    :param monkeypatch: Фикстура для подмены загрузки настроек
    """
    fake = _fake_gui()
    settings = {
        "initial_file": "initial.txt",
        "encrypted_file": "encrypted.txt",
        "decrypted_file": "decrypted.txt",
        "symmetric_key_encrypted": "wrapped.txt",
        "public_key": "public.pem",
        "private_key": "private.pem",
    }
    monkeypatch.setattr(
        app, "load_settings", Mock(return_value=(settings, None))
    )

    app.HybridCryptoApp.load_app_settings(fake)

    assert fake.settings == settings
    fake.gen_pub_key_path.setText.assert_called_once_with("public.pem")
    fake.enc_initial_file_path.setText.assert_called_once_with(
        "initial.txt"
    )
    fake.dec_decrypted_file_path.setText.assert_called_once_with(
        "decrypted.txt"
    )
    fake.tabs.setEnabled.assert_not_called()


def test_load_app_settings_disables_on_error(
    monkeypatch: pytest.MonkeyPatch,
    message_boxes: SimpleNamespace,
) -> None:
    """
    Проверяет блокировку интерфейса при ошибке настроек
    :param monkeypatch: Фикстура для подмены загрузки настроек
    :param message_boxes: Моки диалоговых окон
    """
    fake = _fake_gui()
    monkeypatch.setattr(
        app,
        "load_settings",
        Mock(return_value=(None, "Invalid settings")),
    )

    app.HybridCryptoApp.load_app_settings(fake)

    message_boxes.critical.assert_called_once()
    fake.tabs.setEnabled.assert_called_once_with(False)
    assert fake.settings == {}


@pytest.mark.parametrize("save", [True, False])
def test_browse_file_uses_correct_dialog(
    monkeypatch: pytest.MonkeyPatch,
    save: bool,
) -> None:
    """
    Проверяет выбор диалога сохранения или открытия файла
    :param monkeypatch: Фикстура для подмены файлового диалога
    :param save: Использовать диалог сохранения, если True
    """
    line_edit = Mock()
    line_edit.text.return_value = "test/current.txt"
    dialog = SimpleNamespace(
        getSaveFileName=Mock(return_value=("test/chosen.txt", "")),
        getOpenFileName=Mock(return_value=("test/chosen.txt", "")),
    )
    monkeypatch.setattr(app.QtWidgets, "QFileDialog", dialog, raising=False)

    app.HybridCryptoApp.browse_file(
        None, line_edit, save, "All files (*.*)"
    )

    if save:
        dialog.getSaveFileName.assert_called_once()
        dialog.getOpenFileName.assert_not_called()
    else:
        dialog.getOpenFileName.assert_called_once()
        dialog.getSaveFileName.assert_not_called()
    line_edit.setText.assert_called_once_with("test/chosen.txt")


def test_browse_file_cancel_keeps_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Проверяет сохранение прежнего пути после отмены диалога
    :param monkeypatch: Фикстура для подмены файлового диалога
    """
    line_edit = Mock()
    line_edit.text.return_value = "test/current.txt"
    dialog = SimpleNamespace(
        getOpenFileName=Mock(return_value=("", "")),
    )
    monkeypatch.setattr(app.QtWidgets, "QFileDialog", dialog, raising=False)

    app.HybridCryptoApp.browse_file(
        None, line_edit, False, "All files (*.*)"
    )

    line_edit.setText.assert_not_called()
