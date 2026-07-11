import os
import logging
from datetime import datetime

# Generate log file name based on current date and time
LOG_FILE = f"{datetime.now().strftime('%d-%m-%Y_%H-%M-%S')}.log"

logs_path = os.path.join(os.getcwd(), "logs")

os.makedirs(logs_path, exist_ok=True)

LOG_FILE_PATH = os.path.join(logs_path, LOG_FILE)

# Configure logging settings
logging.basicConfig(
    filename=LOG_FILE_PATH,  # File where logs will be written
    format="[ %(asctime)s ] %(lineno)d %(name)s - %(levelname)s - %(filename)s - %(message)s",
    level=logging.INFO,  # Log level: INFO and above (INFO, WARNING, ERROR, CRITICAL)
)
