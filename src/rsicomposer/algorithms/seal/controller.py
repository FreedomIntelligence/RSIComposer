"""SEAL self-edit, inner adaptation, filtering and outer-SFT decisions."""
from rsicomposer.algorithms.shared.training_schedule import TrainingScheduleController


class SEALController(TrainingScheduleController):
    """ReST-EM over self-edits: keep each document's top_k by reward; outer SFT starts from the CURRENT policy."""
    method, option = 'seal', 'candidates'
    default_width = 2
    phases = ('generate', 'adapt', 'filter', 'train')

    def __init__(self, *, top_k=1, **config):
        self._validate_top_k(top_k)
        self.top_k = top_k
        super().__init__(**config)

    @staticmethod
    def _validate_top_k(value):
        if type(value) is not int or value < 1:
            raise ValueError('top_k must be a positive integer')

    @classmethod
    def validate_config(cls, config):
        config = dict(config)
        cls._validate_top_k(config.pop('top_k', 1))
        super().validate_config(config)

    def _arguments(self):
        arguments = super()._arguments()
        if self.phase == 'filter':
            arguments['top_k'] = self.top_k
        return arguments

    def report(self):
        return {**super().report(), 'top_k': self.top_k}
