import logging
from typing import Dict

import utils
import file_io

logger = logging.getLogger(__name__)


def run_decryption(config: Dict) -> None:
    """Hybrid data decryption."""
    paths = config["paths"]
    cfg = utils.CryptoConfig(**config["constants"])

    logger.info("Starting data decryption")

    logger.debug("Step 1: loading and decrypting symmetric key")
    symmetric_key = utils.get_decrypted_symmetric_key(paths)

    logger.debug("Step 2: reading encrypted data file")
    encrypted_data = file_io.read_file(paths["encrypted_file"])

    logger.debug("Step 3: decrypting data with SM4-CBC")
    decrypted_data = utils.decrypt_data_sm4(encrypted_data, symmetric_key, cfg)

    logger.debug("Step 4: saving decrypted data to disk")
    file_io.save_to_file(decrypted_data, paths["decrypted_file"])

    logger.info("Data decryption completed successfully")