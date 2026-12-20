import logging

from client import TelemetryClient

logger = logging.getLogger(__name__)


class TelemetryDiagnostics:
    DiagnosticChannelConnectionString = "*111#"

    def __init__(self):
        self._telemetry_client = TelemetryClient()
        self.diagnostic_info = ""

    def check_transmission(self):
        logger.info("Transmission check started")
        self.diagnostic_info = ""
        self._telemetry_client.disconnect()

        retryLeft = 3
        while ((not self._telemetry_client.online_status) and retryLeft > 0):
            logger.debug("Connecting to diagnostic channel, attempts left: %d", retryLeft)
            self._telemetry_client.connect(TelemetryDiagnostics.DiagnosticChannelConnectionString)
            retryLeft -= 1

        if not self._telemetry_client.online_status:
            logger.error("Unable to connect to diagnostic channel after 3 attempts")
            raise Exception("Unable to connect.")

        self._telemetry_client.send(TelemetryClient.DIAGNOSTIC_MESSAGE)
        self.diagnostic_info = self._telemetry_client.receive()
        logger.info("Diagnostic info received, length: %d characters", len(self.diagnostic_info))
