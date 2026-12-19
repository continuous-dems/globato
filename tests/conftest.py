import logging

import pytest


def _logger_state(logger):
    return {
        "handlers": list(logger.handlers),
        "level": logger.level,
        "propagate": logger.propagate,
        "disabled": logger.disabled,
        "filters": list(logger.filters),
    }


def _restore_logger(logger, state):
    logger.handlers[:] = state["handlers"]
    logger.setLevel(state["level"])
    logger.propagate = state["propagate"]
    logger.disabled = state["disabled"]
    logger.filters[:] = state["filters"]


@pytest.fixture(autouse=True)
def reset_logging_infrastructure():
    root = logging.getLogger()
    manager = root.manager

    root_state = _logger_state(root)
    disable_level = manager.disable

    logger_states = {
        name: _logger_state(logger)
        for name, logger in manager.loggerDict.items()
        if isinstance(logger, logging.Logger)
    }

    try:
        yield
    finally:
        _restore_logger(root, root_state)
        logging.disable(disable_level)

        for name, logger in list(manager.loggerDict.items()):
            if not isinstance(logger, logging.Logger):
                continue

            if name in logger_states:
                _restore_logger(logger, logger_states[name])
            else:
                # Reset loggers created during the test.
                logger.handlers.clear()
                logger.filters.clear()
                logger.setLevel(logging.NOTSET)
                logger.propagate = True
                logger.disabled = False
