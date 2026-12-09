import logging
import sys

from PyQt5 import QtWidgets
from application import HybridCryptoApp
from logging_config import setup_logging


logger = logging.getLogger("hybrid_crypto.main")


if __name__ == "__main__":
    setup_logging()

    logger.info("Application started")

    app = QtWidgets.QApplication(sys.argv)
    window = HybridCryptoApp()
    window.show()

    exit_code = app.exec_()

    logger.info("Application finished: exit_code=%d", exit_code)

    sys.exit(exit_code)