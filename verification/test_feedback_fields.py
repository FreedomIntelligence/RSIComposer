"""A Lab declares the per-item feedback it can report; each call names the fields its Controller reads.

    PYTHONPATH=src python -m unittest verification.test_feedback_fields
"""
import unittest

from rsicomposer.api import (DEV, SEALED, TRAIN_UNLABELED, ExecutionStatus, FeedbackField, OperationCall,
                             OperationResult, OperationSpec)
from rsicomposer.runtime.orchestration.lab_group import LabGroup

ROW = {'status': 'incorrect', 'input': 'What is 2 plus 2?', 'reference': '4', 'grader_note': 'off by one'}


class _Lab:
    """Reports every fact it holds for one item; what a Controller receives is the Host's cut of it."""
    fields = (FeedbackField('status', 'How the item ended'),
              FeedbackField('input', 'The item text', 'inputs'),
              FeedbackField('reference', 'The reference answer', 'labels'))

    def __init__(self, row=ROW):
        self.row, self.calls = row, []

    def describe(self):
        return (OperationSpec('evaluate', 'Score a candidate', {'type': 'object'}),)

    def split_roles(self):
        return {'dev': DEV, 'unlabeled': TRAIN_UNLABELED, 'test': SEALED}

    def feedback_fields(self):
        return self.fields

    def execute(self, call):
        self.calls.append(call)
        return OperationResult('scored', (), False, data={'feedback': [dict(self.row)]}, call_id=call.call_id)


class _FreeFormLab(_Lab):
    """A Lab that declares no fields keeps writing whatever feedback it wants."""
    fields = ()

    def execute(self, call):
        return OperationResult('scored', (), False, data={'feedback': ['2/3 trials correct']}, call_id=call.call_id)


class _Controller:
    def __init__(self, *fields):
        self.fields = fields

    def required_feedback(self):
        return {'lab': self.fields}


def _group(lab):
    group = LabGroup()
    group.add('lab', lab)
    return group


def _evaluate(group, **arguments):
    return group.execute(OperationCall('lab.evaluate', arguments))


class FeedbackFieldTests(unittest.TestCase):
    def test_a_call_receives_the_fields_it_named_and_nothing_else(self):
        lab = _Lab()
        group = _group(lab)
        receipt = _evaluate(group, split='dev', feedback=['status', 'input'])
        self.assertEqual(receipt.data['feedback'], [{'status': 'incorrect', 'input': ROW['input']}])
        # The same Lab and item for a Controller that reads only the status, and for one that reads nothing.
        self.assertEqual(_evaluate(group, split='dev', feedback=['status']).data['feedback'], [{'status': 'incorrect'}])
        self.assertEqual(_evaluate(group, split='dev').data['feedback'], [])
        self.assertEqual(len(lab.calls), 3)

    def test_the_host_rejects_a_request_before_the_lab_runs(self):
        cases = (({'split': 'dev', 'feedback': ['grader_note']}, 'declares no feedback field grader_note'),
                 ({'split': 'unlabeled', 'feedback': ['status', 'reference']}, 'does not show feedback field reference'),
                 ({'feedback': ['status']}, 'must name its split'),
                 ({'split': 'dev', 'feedback': 'status'}, 'array of distinct field names'),
                 ({'split': 'dev', 'feedback': ['status', 'status']}, 'array of distinct field names'))
        for arguments, message in cases:
            with self.subTest(arguments=arguments):
                lab = _Lab()
                receipt = _evaluate(_group(lab), **arguments)
                self.assertEqual(receipt.status, ExecutionStatus.FAILED)
                self.assertIn(message, receipt.error)
                self.assertEqual(lab.calls, [])
        # The unlabeled split still shows what does not depend on labels.
        receipt = _evaluate(_group(_Lab()), split='unlabeled', feedback=['status', 'input'])
        self.assertEqual(receipt.data['feedback'], [{'status': 'incorrect', 'input': ROW['input']}])

    def test_a_lab_that_omits_a_requested_field_fails_the_receipt(self):
        receipt = _evaluate(_group(_Lab({'status': 'incorrect'})), split='dev', feedback=['status', 'input'])
        self.assertEqual(receipt.status, ExecutionStatus.FAILED)
        self.assertIn('lacks a requested feedback field', receipt.error)

    def test_a_controller_is_checked_against_the_lab_before_the_run(self):
        group = _group(_Lab())
        group.validate_controller(_Controller('status', 'reference'))
        group.validate_controller(_Controller())
        with self.assertRaisesRegex(ValueError, 'Lab lab does not declare: grader_note'):
            group.validate_controller(_Controller('status', 'grader_note'))
        with self.assertRaisesRegex(ValueError, 'does not declare: status'):
            _group(_FreeFormLab()).validate_controller(_Controller('status'))

    def test_declared_fields_are_part_of_the_lab_identity_and_other_labs_are_untouched(self):
        declared = _group(_Lab()).profile_identity()['lab']['feedback_fields']
        self.assertEqual([(row['name'], row['needs']) for row in declared],
                         [('status', 'results'), ('input', 'inputs'), ('reference', 'labels')])
        group = _group(_FreeFormLab())
        self.assertNotIn('feedback_fields', group.profile_identity()['lab'])
        self.assertEqual(_evaluate(group, split='dev', feedback=['anything']).data['feedback'], ['2/3 trials correct'])

    def test_field_declarations_are_validated(self):
        with self.assertRaisesRegex(ValueError, 'needs results, inputs or labels'):
            FeedbackField('status', 'How the item ended', 'everything')

        class Duplicated(_Lab):
            fields = (FeedbackField('status', 'One'), FeedbackField('status', 'Two'))
        with self.assertRaisesRegex(TypeError, 'distinctly named FeedbackField'):
            _group(Duplicated())


if __name__ == '__main__':
    unittest.main()
