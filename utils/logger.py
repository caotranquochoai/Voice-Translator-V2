import logging
import os
from logging.handlers import RotatingFileHandler
from PyQt5.QtCore import QObject, pyqtSignal

class QtLogHandler(logging.Handler, QObject):
    """
    A custom logging handler that emits a Qt signal for each log record.
    This allows log messages to be displayed in a PyQt GUI in a thread-safe manner.
    """
    log_received = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__()
        QObject.__init__(self, parent)
        self.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

    def emit(self, record):
        """
        Emits a Qt signal with the formatted log message.
        """
        msg = self.format(record)
        self.log_received.emit(msg)

def setup_logger():
    """
    Configures and returns the root logger for the application.
    - Logs to a rotating file in the 'logs' directory.
    - Logs to the console (stdout).
    - Returns a QtLogHandler instance to be connected to the GUI.
    """
    # Create logs directory if it doesn't exist
    if not os.path.exists('logs'):
        os.makedirs('logs')

    # Basic configuration
    log_level = logging.INFO
    log_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # Get root logger
    logger = logging.getLogger()
    logger.setLevel(log_level)

    # Remove any existing handlers to avoid duplicate logs
    if logger.hasHandlers():
        logger.handlers.clear()

    # File handler (rotating)
    file_handler = RotatingFileHandler('logs/app.log', maxBytes=5*1024*1024, backupCount=2, encoding='utf-8')
    file_handler.setFormatter(log_formatter)
    logger.addHandler(file_handler)

    # Console handler
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(log_formatter)
    logger.addHandler(stream_handler)

    # Qt handler for GUI
    qt_handler = QtLogHandler()
    logger.addHandler(qt_handler)
    
    logging.info("Logger configured.")
    
    return qt_handler
