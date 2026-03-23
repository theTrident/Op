import logging
import textwrap
import time
import os

LOG_LEVEL_MAP = {'NOTSET': 0, 'DEBUG': 10, 'INFO': 20, 'WARNING': 30, 'ERROR': 40, 'CRITICAL': 50}
LOG_NAME = 'AGOPS'
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

ENV_LOG_LEVEL = os.environ.get('COMPILER_LOG_LEVEL', "INFO")
assert ENV_LOG_LEVEL in LOG_LEVEL_MAP, "env COMPILER_LOG_LEVEL matches no situation"
LOG_LEVEL = (20 if ENV_LOG_LEVEL is None or ENV_LOG_LEVEL == '' else LOG_LEVEL_MAP[ENV_LOG_LEVEL])
local_time = time.strftime("%y%m%d%H%M%S", time.localtime())
LOG_FILE_NAME = f'{LOG_NAME}_{local_time}.log'
logging.addLevelName(logging.INFO, "2m[INFO ]")
logging.addLevelName(logging.DEBUG, "3m[DEBUG]")
logging.addLevelName(logging.WARNING, "5m[WARN ]")
logging.addLevelName(logging.ERROR, "1m[ERROR]")

file_wrapper = textwrap.TextWrapper(width=170, subsequent_indent=' ' * 41)
stream_wrapper = textwrap.TextWrapper(width=150, subsequent_indent=' ' * 8)


class FileWrapperFormatter(logging.Formatter):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.wrapper = file_wrapper

    def format(self, record):
        message = super().format(record)
        if "\n" in message:
            message_list = str.splitlines(message)
            message = ''
            for m in message_list:
                message += m
        return message


class StreamWrapperFormatter(logging.Formatter):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.wrapper = stream_wrapper

    def format(self, record):
        message = super().format(record)
        if "\n" in message:
            message_list = str.splitlines(message)
            message = ''
            for m in message_list:
                message += m
        return message


logger = logging.getLogger(LOG_NAME)
logger.setLevel(LOG_LEVEL)
if not logger.handlers:
    # show to terminal
    ch = logging.StreamHandler()
    terminal_formatter = StreamWrapperFormatter("\033[1;3%(levelname)s\033[0m %(message)s", datefmt=DATE_FORMAT)
    ch.setFormatter(terminal_formatter)
    # save to file
    fh = logging.FileHandler(LOG_FILE_NAME)
    file_formatter = FileWrapperFormatter("%(asctime)s %(name)s %(levelname)s %(message)s", datefmt=DATE_FORMAT)
    fh.setFormatter(file_formatter)
    # total
    logger.addHandler(ch)
    logger.addHandler(fh)

if __name__ == '__main__':
    logger.info("normal msg")
    logger.debug("debug msg")
    logger.warning("warning msg")
    logger.error("error msg")
