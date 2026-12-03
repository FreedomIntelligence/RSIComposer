"""FunSearch config validation; kept apart from controller.py and lab.py, which import optional NumPy."""
from ..shared.options import checked_options, nonempty_text, nonnegative_number, positive_integers, seed

_COUNTS = ('proposals', 'samples_per_prompt', 'islands', 'reset_every', 'development_count',
           'heldout_count', 'max_output_tokens')


def validate_controller(config):
    checked_options(config, (*_COUNTS, 'seed', 'source_dir', 'condition', 'temperature'),
                    ('samplers', 'evaluators'), 'the funsearch Controller config')
    positive_integers(config, (*_COUNTS, 'samplers', 'evaluators'), 'FunSearch')
    seed(config['seed'], 'FunSearch')
    nonempty_text(config, ('source_dir',), 'FunSearch')
    if config['condition'] not in ('evolution', 'frozen_parents'):
        raise ValueError('FunSearch condition must be evolution or frozen_parents')
    nonnegative_number(config['temperature'], 'FunSearch temperature')


def validate_lab(config):
    checked_options(config, ('development_count', 'heldout_count'), (), 'the funsearch Lab config')
    positive_integers(config, ('development_count', 'heldout_count'), 'FunSearch')
