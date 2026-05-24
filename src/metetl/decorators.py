import time
from functools import wraps
from metetl.logging_config import setup_logger

logger = setup_logger()

def time_it(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.debug(f"{func.__name__} выполнена за {elapsed:.6f} сек")
        return result
    return wrapper