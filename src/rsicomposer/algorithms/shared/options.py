"""Value checks shared by the method packages' config validators."""
import math

from rsicomposer.api import reject_unknown_options


def checked_options(config, required, optional, owner):
    """config, which must hold every required option and no unknown one; owner says where it lives."""
    reject_unknown_options(config, {*required, *optional}, owner)
    missing = sorted(set(required) - config.keys())
    if missing:
        raise ValueError(f'Missing option {", ".join(f"`{key}`" for key in missing)} in {owner}')
    return config


def positive_integers(config, keys, method):
    for key in keys:
        if key in config and (type(config[key]) is not int or config[key] < 1):
            raise ValueError(f'{method} {key} must be a positive integer')


def nonnegative_number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be finite and nonnegative')


def seed(value, method):
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError(f'{method} seed must be an integer from 0 through 2**32 - 1')


def nonempty_text(config, keys, method):
    for key in keys:
        if key in config and (not isinstance(config[key], str) or not config[key].strip()):
            raise ValueError(f'{method} {key} must be nonempty text')
