"""Shared by every service and the miner CLI."""

import sys

from loguru import logger

# a service's log file under pm2 is no terminal, where loguru would leave its colours out
logger.remove()
logger.add(sys.stderr, colorize=True)
