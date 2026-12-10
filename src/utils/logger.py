import logging
import sys

LOG_FORMAT = '%(asctime)s | %(levelname)-7s | %(name)-24s | %(message)s'
DATE_FORMAT = '%H:%M:%S'
DEFAULT_LEVEL = logging.INFO


def setup_logging(level=DEFAULT_LEVEL):
    logging.basicConfig(
        level=level,
        format=LOG_FORMAT,
        datefmt=DATE_FORMAT,
        stream=sys.stdout,
        force=True,
    )
