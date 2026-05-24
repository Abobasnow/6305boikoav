import logging
import logging.config
import json
import os

_logger_initialized = False

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "logging_config.json")


def setup_logger():
    global _logger_initialized

    if _logger_initialized:
        return logging.getLogger("metetl")

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config_dict = json.load(f)

    handlers = config_dict.get("handlers", {})
    for name, handler in handlers.items():
        if handler.get("filename"):
            log_dir = os.path.dirname(handler["filename"])
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)

    logging.config.dictConfig(config_dict)

    _logger_initialized = True
    return logging.getLogger("metetl")