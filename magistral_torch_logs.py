"""Filter known compatibility warnings in the isolated serving process."""

import logging


_DEPRECATIONS = {
    "torch._opaque_base": {
        "torch._opaque_base is deprecated, use torch._custom_class_base instead",
    },
    "torch._library.opaque_object": {
        "register_opaque_type is deprecated, use register_custom_class instead",
        "typ='value' is deprecated, use typ='constant' instead",
    },
}


def _keep_record(record: logging.LogRecord) -> bool:
    return record.levelno != logging.WARNING or record.getMessage() not in _DEPRECATIONS[record.name]


def install() -> None:
    for name in _DEPRECATIONS:
        logging.getLogger(name).addFilter(_keep_record)
