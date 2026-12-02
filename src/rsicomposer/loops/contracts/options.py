"""Configuration errors that name the offending key and what is accepted."""
from difflib import get_close_matches


def suggestion(name, choices):
    """' Did you mean `x`?' for the closest choice, or an empty string."""
    close = get_close_matches(str(name), [str(choice) for choice in choices], n=1, cutoff=0.6)
    return f' Did you mean `{close[0]}`?' if close else ''


def reject_unknown_options(config, allowed, owner):
    """Raise ValueError naming every key of `config` outside `allowed`.

    `owner` says where the keys live, for example 'rest_em controller config' or
    'backends.gpu'. A method's validator calls this first, then checks values.
    """
    if not isinstance(config, dict):
        raise ValueError(f'{owner} must be an object of settings')
    allowed = sorted(allowed)
    unknown = sorted(str(key) for key in config if key not in allowed)
    if not unknown:
        return
    names = ', '.join(f'`{key}`' for key in unknown)
    hint = suggestion(unknown[0], allowed) if len(unknown) == 1 else ''
    raise ValueError(f'Unknown option {names} in {owner}.{hint} Accepted: {", ".join(allowed) or "(none)"}')


def unknown_name(kind, name, choices, *, plugin_hint=True):
    """The message for selecting an unregistered method, Controller or Lab."""
    hint = suggestion(name, choices)
    where = ' Run `rsicomposer catalog` to list registered names'
    where += '; load your own with --plugin.' if plugin_hint else '.'
    return f'Unknown {kind}: {name!r}.{hint}{where}'
