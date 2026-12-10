import pytest
from check_utils import check_login, check_secure_user_data, check_unsecure_user_data


VALID_SALT = 'a' * 32
VALID_HASH = 'b' * 64


@pytest.mark.parametrize('valid_login',
    ['abc', 'pushka_boom', 'a' * 20, 'SUPERuser', 'nokia2007', ])
def test_check_valid_login(valid_login):
    assert check_login(valid_login) is True


@pytest.mark.parametrize('invalid_login',
    ['', 'gretl**', 'a' * 21, 'gg', 'что почему', ])
def test_check_invalid_login(invalid_login):
    assert check_login(invalid_login) is False


@pytest.mark.parametrize('user_info',
    [ {'salt': VALID_SALT, 'hash': VALID_HASH} ]) 
def test_check_secure_valid_user_data(user_info):
    assert check_secure_user_data(user_info, 'login') is True


@pytest.mark.parametrize('user_info',
    [ ('not a dict'),
      ({'salt': VALID_SALT}),
      ({'hash': VALID_HASH}),
      ({'salt': '', 'hash': VALID_HASH}),
      ({'salt': VALID_SALT, 'hash': ''}),
      ({'salt': VALID_SALT + 'a', 'hash': VALID_HASH}),
      ({'salt': VALID_SALT, 'hash': VALID_HASH + 'b'}), ]) 
def test_check_secure_invalid_user_data(user_info):
    assert check_secure_user_data(user_info, 'login') is False


def test_check_unsecure_valid_user_data():
    assert check_unsecure_user_data(VALID_HASH, 'login') is True


@pytest.mark.parametrize('user_info',
    [ ({'warning': 'it is a dict'}),
      (VALID_HASH + 'b'),
      (''), ]) 
def test_check_unsecure_invalid_user_data(user_info):
    assert check_unsecure_user_data(user_info, 'login') is False