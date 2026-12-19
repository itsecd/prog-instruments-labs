import logging
from typing import Dict

import utils
import file_io

logger = logging.getLogger(__name__)


def run_generation(config: Dict) -> None:
    """Hybrid key generation."""
    paths = config["paths"]
    cfg = utils.CryptoConfig(**config["constants"])

    logger.info("Starting hybrid key generation")

    logger.debug("Step 1: generating symmetric key (SM4, %d bytes)", cfg.sm4_key_size_bytes)
    sym_key = utils.generate_symmetric_key(cfg)

    logger.debug("Step 2: generating RSA private key (%d bits)", cfg.rsa_key_size_bits)
    priv_key = utils.generate_rsa_private_key(cfg)

    logger.debug("Step 3: deriving RSA public key and serializing both to PEM")
    pub_key = utils.derive_rsa_public_key(priv_key)
    priv_key_pem = utils.serialize_rsa_private_key(priv_key)
    pub_key_pem = utils.serialize_rsa_public_key(pub_key)

    logger.debug("Step 4: encrypting symmetric key with RSA public key (OAEP)")
    enc_sym_key = utils.encrypt_symmetric_key(sym_key, pub_key)

    logger.debug("Step 5: saving key artifacts to disk")
    file_io.save_to_file(priv_key_pem, paths["secret_key"])
    file_io.save_to_file(pub_key_pem, paths["public_key"])
    file_io.save_to_file(enc_sym_key, paths["symmetric_key"])

    logger.info("Key generation completed successfully")