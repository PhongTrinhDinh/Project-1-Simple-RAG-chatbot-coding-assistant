import logging
import os
from logging.handlers import RotatingFileHandler

def get_logger(module_name: str):
    """
    Creates and returns a logger instance with dual output: 
    1. Console (Standard Output)
    2. File (logs/app.log and logs/{module_name}.log)
    """
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    logger = logging.getLogger(module_name)
    logger.setLevel(logging.INFO)

    # Prevent duplicate handlers if the logger is already initialized
    if not logger.handlers:
        # Formatter: [Timestamp] [Level] [Module] message
        formatter = logging.Formatter(
            '[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        # 1. Console Handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # 2. Main Application Log File (app.log)
        main_file_handler = RotatingFileHandler(
            os.path.join(log_dir, "app.log"),
            maxBytes=5*1024*1024, # 5MB
            backupCount=3,
            encoding='utf-8'
        )
        main_file_handler.setFormatter(formatter)
        logger.addHandler(main_file_handler)

        # 3. Module-specific Log File (e.g., data_pipeline.log)
        module_file_handler = RotatingFileHandler(
            os.path.join(log_dir, f"{module_name.split('.')[-1]}.log"),
            maxBytes=2*1024*1024, # 2MB
            backupCount=2,
            encoding='utf-8'
        )
        module_file_handler.setFormatter(formatter)
        logger.addHandler(module_file_handler)

    return logger
