import pytest
from check_utils import check_login, check_secure_user_data, check_unsecure_user_data


VALID_SALT = 'a' * 32
VALID_HASH = 'b' * 64


@pytest.mark.parametrize('login, expected',
    [('abc', True),
     ('pushka_boom', True),
     ('a' * 20, True),
     ('SUPERuser', True),
     ('nokia2007', True),
     ('', False),
     ('gretl**', False),
     ('a' * 21, False),
     ('gg', False),
     ('что почему', False), ])
def test_check_login(login, expected):
    assert check_login(login) is expected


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