import pytest
from loguru import logger

@pytest.fixture(autouse = True, scope = 'session')
def disable_logger():
    logger.disable('')
    yield
    logger.enable('')
