import logging
from typing import Dict

import utils
import file_io

logger = logging.getLogger(__name__)


def run_encryption(config: Dict) -> None:
    """Hybrid data encryption."""
    paths = config["paths"]
    cfg = utils.CryptoConfig(**config["constants"])

    logger.info("Starting data encryption")

    logger.debug("Step 1: loading and decrypting symmetric key")
    symmetric_key = utils.get_decrypted_symmetric_key(paths)

    logger.debug("Step 2: reading plaintext file")
    plaintext = file_io.read_file(paths["initial_file"])

    logger.debug("Step 3: encrypting data with SM4-CBC")
    encrypted_data = utils.encrypt_data_sm4(plaintext, symmetric_key, cfg)

    logger.debug("Step 4: saving encrypted data to disk")
    file_io.save_to_file(encrypted_data, paths["encrypted_file"])

    logger.info("Data encryption completed successfully")