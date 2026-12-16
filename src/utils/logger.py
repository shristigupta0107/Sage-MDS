import logging
import os
from datetime import datetime


def setup_logger(
    name="SAGE-MDS",
    log_dir="outputs/logs",
    level=logging.INFO
):

    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(name)

    logger.setLevel(level)

    # Prevent duplicate handlers.
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(name)s | "
        "%(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    console_handler = logging.StreamHandler()

    console_handler.setFormatter(formatter)

    # File handler
    log_filename = (
        datetime.now().strftime("sage_mds_%Y%m%d.log")
    )

    log_path = os.path.join(
        log_dir,
        log_filename
    )

    file_handler = logging.FileHandler(
        log_path,
        encoding="utf-8"
    )

    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


logger = setup_logger()


if __name__ == "__main__":

    logger.info("SAGE-MDS logger initialized.")

    logger.warning("This is a sample warning.")

    logger.error("This is a sample error.")