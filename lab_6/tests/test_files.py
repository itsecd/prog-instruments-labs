import pytest
import json
from file_utils import read_json_file, write_json_file, safe_load_database

@pytest.fixture(scope = 'function')
def file_path(tmpdir):
    path = tmpdir.mkdir('test_database').join('users_info.json')
    return path

def test_read(file_path):
    expected_info = {'info': 'Hi! Hello!'}
    file_path.write( json.dumps(expected_info) )
    
    info = read_json_file( str(file_path) )
    assert info == expected_info


def test_write(file_path):
    expected_info = {'info': 'Hi! Hello!'}
    write_json_file( str(file_path), expected_info )

    info = json.loads( file_path.read() )
    assert info == expected_info


def test_safe_load_database_success(file_path):
    expected_info = {'info': 'Hi! Hello!'}
    file_path.write( json.dumps(expected_info) )
    
    info = safe_load_database( str(file_path) )
    assert info == expected_info


def test_safe_load_database_not_found(tmpdir):
    not_existing_file_path = tmpdir.mkdir('test_database').join('missing.json')

    info = safe_load_database( str(not_existing_file_path) )
    assert info is None


def test_safe_load_database_damaged(file_path):
    file_path.write('Hi! Hello!')
    
    info = safe_load_database( str(file_path) )
    assert info is None