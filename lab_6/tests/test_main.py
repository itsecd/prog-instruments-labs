import pytest
import sys
import main as app
from unittest.mock import Mock


def test_main_sec_reg(monkeypatch):
    args = ['main.py', '-sec', '-reg', '-l', 'minialbina', '-p', '12345']
    monkeypatch.setattr(sys, 'argv', args)

    mock_load = Mock(return_value = {})
    mock_hash = Mock(return_value = 'fake_hash')
    mock_salt = Mock(return_value = 'fake_salt')
    mock_write = Mock()

    monkeypatch.setattr(app, 'safe_load_database', mock_load)
    monkeypatch.setattr(app, 'generate_salt', mock_salt)
    monkeypatch.setattr(app, 'calculate_hash', mock_hash)
    monkeypatch.setattr(app, 'write_json_file', mock_write)
    
    app.main()

    mock_load.assert_called_once_with(app.DB_SALT)
    mock_salt.assert_called_once()
    mock_hash.assert_called_once_with('12345', 'fake_salt')

    expected_database = {'minialbina': {'hash': 'fake_hash', 'salt': 'fake_salt'}}
    mock_write.assert_called_once_with(app.DB_SALT, expected_database)


def test_main_sec_auth_success(monkeypatch):
    args = ['main.py', '-sec', '-auth', '-l', 'minialbina', '-p', '12345']
    monkeypatch.setattr(sys, 'argv', args)

    database = {'minialbina': {'hash': 'saved_hash', 'salt': 'saved_salt'}}
    mock_load = Mock(return_value = database)
    mock_hash = Mock(return_value = 'saved_hash')
    mock_database_check = Mock(return_value = True)

    monkeypatch.setattr(app, 'safe_load_database', mock_load)
    monkeypatch.setattr(app, 'check_secure_user_data', mock_database_check)
    monkeypatch.setattr(app, 'calculate_hash', mock_hash)
    
    app.main()

    mock_load.assert_called_once_with(app.DB_SALT)
    mock_database_check.assert_called_once_with(database['minialbina'], 'minialbina')
    mock_hash.assert_called_once_with('12345', 'saved_salt')


def test_main_unsec_reg(monkeypatch):
    args = ['main.py', '-unsec', '-reg', '-l', 'minialbina', '-p', '12345']
    monkeypatch.setattr(sys, 'argv', args)

    mock_load = Mock(return_value = {})
    mock_hash = Mock(return_value = 'fake_hash')
    mock_write = Mock()

    monkeypatch.setattr(app, 'safe_load_database', mock_load)
    monkeypatch.setattr(app, 'calculate_hash', mock_hash)
    monkeypatch.setattr(app, 'write_json_file', mock_write)
    
    app.main()

    mock_load.assert_called_once_with(app.DB_NOSALT)
    mock_hash.assert_called_once_with('12345')

    expected_database = {'minialbina': 'fake_hash'}
    mock_write.assert_called_once_with(app.DB_NOSALT, expected_database)


def test_main_unsec_auth_success(monkeypatch):
    args = ['main.py', '-unsec', '-auth', '-l', 'minialbina', '-p', '12345']
    monkeypatch.setattr(sys, 'argv', args)

    database = {'minialbina': 'saved_hash'}
    mock_load = Mock(return_value = database)
    mock_hash = Mock(return_value = 'saved_hash')
    mock_database_check = Mock(return_value = True)

    monkeypatch.setattr(app, 'safe_load_database', mock_load)
    monkeypatch.setattr(app, 'check_unsecure_user_data', mock_database_check)
    monkeypatch.setattr(app, 'calculate_hash', mock_hash)
    
    app.main()

    mock_load.assert_called_once_with(app.DB_NOSALT)
    mock_database_check.assert_called_once_with(database['minialbina'], 'minialbina')
    mock_hash.assert_called_once_with('12345')


def test_main_sec_auth_not_found(monkeypatch):
    args = ['main.py', '-sec', '-auth', '-l', 'not_found', '-p', 'illit']
    monkeypatch.setattr(sys, 'argv', args)

    database = {'minialbina': {'hash': 'saved_hash', 'salt': 'saved_salt'}}
    mock_load = Mock(return_value = database)
    mock_database_check = Mock()

    monkeypatch.setattr(app, 'safe_load_database', mock_load)
    monkeypatch.setattr(app, 'check_secure_user_data', mock_database_check)
    
    app.main()

    mock_load.assert_called_once_with(app.DB_SALT)
    mock_database_check.assert_not_called()


def test_main_unsec_auth_not_found(monkeypatch):
    args = ['main.py', '-unsec', '-auth', '-l', 'not_found', '-p', 'illit']
    monkeypatch.setattr(sys, 'argv', args)

    database = {'minialbina': 'saved_hash'}
    mock_load = Mock(return_value = database)
    mock_database_check = Mock()

    monkeypatch.setattr(app, 'safe_load_database', mock_load)
    monkeypatch.setattr(app, 'check_unsecure_user_data', mock_database_check)
    
    app.main()

    mock_load.assert_called_once_with(app.DB_NOSALT)
    mock_database_check.assert_not_called()


@pytest.mark.parametrize('invalid_args',
    [(['main.py']),
     (['main.py', '-reg', '-l', 'minialbina', '-p', '12345']),
     (['main.py', '-sec', '-l', 'minialbina', '-p', '12345']),
     (['main.py', '-reg', '-sec', '-p', '12345']),
     (['main.py', '-reg', '-sec', '-l', 'minialbina']),
     (['main.py', '-reg', '-auth', '-sec', '-l', 'minialbina', '-p', '12345']),
     (['main.py', '-reg', '-sec', '-unsec', '-l', 'minialbina', '-p', '12345']), ])
def test_args(monkeypatch, invalid_args):
    monkeypatch.setattr(sys, 'argv', invalid_args)

    with pytest.raises(SystemExit) as e:
        app.main()


@pytest.mark.parametrize('diff_args, database',
    [(['main.py', '-reg', '-sec', '-l', 'minialbina', '-p', '12345'], app.DB_SALT),
     (['main.py', '-reg', '-unsec', '-l', 'minialbina', '-p', '12345'], app.DB_NOSALT),
     (['main.py', '-auth', '-sec', '-l', 'minialbina', '-p', '12345'], app.DB_SALT),
     (['main.py', '-auth', '-unsec', '-l', 'minialbina', '-p', '12345'], app.DB_NOSALT), ])
def test_empty_database(monkeypatch, diff_args, database):
    monkeypatch.setattr(sys, 'argv', diff_args)

    mock_load = Mock(return_value = None)
    mock_hash = Mock()

    monkeypatch.setattr(app, 'safe_load_database', mock_load)
    monkeypatch.setattr(app, 'calculate_hash', mock_hash)

    app.main()

    mock_load.assert_called_once_with(database)
    mock_hash.assert_not_called()


@pytest.mark.parametrize('diff_reg_args, database',
    [(['main.py', '-reg', '-sec', '-l', 'minialbina', '-p', '12345'], app.DB_SALT),
     (['main.py', '-reg', '-unsec', '-l', 'minialbina', '-p', '12345'], app.DB_NOSALT), ])
def test_existing_user(monkeypatch, diff_reg_args, database):
    monkeypatch.setattr(sys, 'argv', diff_reg_args)

    database_info = {'minialbina': 'saved_hash'}
    mock_load = Mock(return_value = database_info)
    mock_hash = Mock()

    monkeypatch.setattr(app, 'safe_load_database', mock_load)
    monkeypatch.setattr(app, 'calculate_hash', mock_hash)

    app.main()

    mock_load.assert_called_once_with(database)
    mock_hash.assert_not_called()


def test_main_sec_auth_wrong_password(monkeypatch):
    args = ['main.py', '-auth', '-sec', '-l', 'minialbina', '-p', '12345']
    monkeypatch.setattr(sys, 'argv', args)

    database_info = {'minialbina': {'hash': 'saved_hash', 'salt': 'saved_salt'}}
    mock_load = Mock(return_value = database_info)
    mock_check = Mock(return_value = True)
    mock_hash = Mock(return_value = 'diff_hash')
    mock_warning = Mock()

    monkeypatch.setattr(app, 'safe_load_database', mock_load)
    monkeypatch.setattr(app, 'check_secure_user_data', mock_check)
    monkeypatch.setattr(app, 'calculate_hash', mock_hash)
    monkeypatch.setattr(app.logger, 'warning', mock_warning)

    app.main()

    mock_hash.assert_called_once_with('12345', 'saved_salt')
    mock_warning.assert_called_once()


def test_main_unsec_auth_wrong_password(monkeypatch):
    args = ['main.py', '-auth', '-unsec', '-l', 'minialbina', '-p', '12345']
    monkeypatch.setattr(sys, 'argv', args)

    database_info = {'minialbina': 'saved_hash'}
    mock_load = Mock(return_value = database_info)
    mock_check = Mock(return_value = True)
    mock_hash = Mock(return_value = 'diff_hash')
    mock_warning = Mock()

    monkeypatch.setattr(app, 'safe_load_database', mock_load)
    monkeypatch.setattr(app, 'check_unsecure_user_data', mock_check)
    monkeypatch.setattr(app, 'calculate_hash', mock_hash)
    monkeypatch.setattr(app.logger, 'warning', mock_warning)

    app.main()

    mock_hash.assert_called_once_with('12345')
    mock_warning.assert_called_once()
