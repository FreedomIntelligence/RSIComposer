"""Run the CLI with a four-ticket development fixture and deterministic mock models.

    PYTHONPATH=src python -m unittest verification.test_drsi_task_context
"""
from contextlib import redirect_stdout
from dataclasses import asdict
from io import StringIO
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsicomposer.api import DEV, GenerationRequest, GenerationResponse, MetricSpec, OperationResult, OperationSpec
from rsicomposer.backends.serving.chat_completions import MockModelBackend
from rsicomposer.cli import main


TASK = 'Route support tickets to billing, shipping, or access. Minimize time lost to misrouting.'
METRIC = MetricSpec('mean_ticket_misroute_minutes', 'minimize', 'support-ticket/misroute-minutes-v1')
# Ticket text, expected queue and minutes lost if sent to another queue.
DEV_TICKETS = (
    ('I was charged twice for my order.', 'billing', 3),
    ('When will my refund arrive?', 'billing', 3),
    ('Where is my parcel?', 'shipping', 2),
    ('My password reset link expired.', 'access', 16),
)
SEED = 'Default to shipping.'
CONTROL = 'Route "charged" to billing. Route "refund" to billing. ' + SEED
WINNER = 'Route "password" to access. ' + SEED
TIED = 'Route "reset" to access. ' + SEED
ACCESS_RULE = 'Prioritize keywords that identify costly access issues.'
TIE_RULE = 'Try a different keyword for the costly queue.'


class TicketLab:
    """Test-only Lab. Each receipt measures the actor on every labeled ticket."""

    def __init__(self, context, config):
        self.models = context.models
        self.actor = context.roles['actor']
        self.measured = {}

    def describe(self):
        return (OperationSpec('evaluate', 'Score all development tickets', {'type': 'object'}),
                OperationSpec('select', 'Select a measured instruction by call ID', {'type': 'object'}))

    def split_roles(self):
        return {'dev': DEV}

    def primary_metric(self):
        return METRIC

    def evaluation_operations(self):
        return ('evaluate',)

    def execute(self, call):
        if call.name == 'select':
            selected = call.arguments['evaluation_call_id']
            return OperationResult('Selected measured instruction', (), False,
                                   data={'evaluation_call_id': selected, 'instruction': self.measured[selected]})
        if call.name != 'evaluate' or call.arguments['split'] != 'dev':
            raise ValueError('Expected evaluation on the ticket development split')
        instruction = call.arguments['instruction']
        responses = [self.models.generate(GenerationRequest('actor', self.actor, text, system=instruction))
                     for text, _, _ in DEV_TICKETS]
        minutes = sum(cost for (_, queue, cost), response in zip(DEV_TICKETS, responses, strict=True)
                      if response.text.strip() != queue)
        self.measured[call.call_id] = instruction
        return OperationResult('Scored ticket routing', (), any(r.simulated for r in responses), data={
            'split': 'dev', 'scored': True, 'count': len(responses), 'evaluation_call_id': call.call_id,
            'quality_metrics': {METRIC.name: minutes / len(responses)},
        })


def register(registry):
    # The CLI loads this verification file as its sole registration plugin.
    registry.register_lab('ticket_routing_fixture', TicketLab, version='1')


def fixture_reply(request):
    if request.role == 'actor':
        routes = re.findall(r'Route "([^"]+)" to (\w+)\.', request.system)
        text = next((queue for word, queue in routes if word in request.prompt.lower()), 'shipping')
    else:
        data = json.loads(request.prompt)
        if request.system.startswith('DRSI rule proposal'):
            text = json.dumps({'rule': ACCESS_RULE if data['incumbent'] == SEED else TIE_RULE})
        elif request.system.startswith('DRSI solver proposal'):
            instruction = {ACCESS_RULE: WINNER, TIE_RULE: TIED}.get(data['mutation_rule'], CONTROL)
            text = json.dumps({'instruction': instruction})
        else:
            raise AssertionError(f'Unknown fixture request: {request.system}')
    return GenerationResponse(text, request.model, simulated=True)


class PromptSearchTaskContextTest(unittest.TestCase):
    def test_ticket_routing_minimizes_measured_cost_and_keeps_the_incumbent_on_a_tie(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        model = {'backend_id': 'fixture', 'model_id': 'ticket-model', 'revision': 'v1'}
        config = root / 'launch.json'
        config.write_text(json.dumps({
            'objective': 'Compare ticket-routing instructions', 'data_dir': str(root / 'run'),
            'backends': {'fixture': {'kind': 'mock'}},
            'roles': {'actor': model, 'decision_maker': model},
            'framework': {'controller': {'name': 'drsi_prompt_search', 'config': {
                'mode': 'prompt_search', 'lab': 'text', 'task_description': TASK,
                'initial_instruction': SEED, 'rounds': 2, 'unlock': 'always'}},
                'labs': {'text': {'name': 'ticket_routing_fixture'}}},
        }), encoding='utf-8')
        argv = ['rsicomposer', 'run', '--config', str(config), '--plugin', __file__, '--no-monitor']
        with (patch.object(sys, 'argv', argv), redirect_stdout(StringIO()) as output,
              patch.object(MockModelBackend, 'generate', side_effect=fixture_reply) as transport):
            main()
        result = json.loads(output.getvalue())
        self.assertEqual(result['status'], 'finished')
        report = result['controller_report']
        self.assertEqual((report['lab'], report['metric']), ('text', asdict(METRIC)))
        self.assertNotIn('"accuracy":', json.dumps(report))
        first, second = report['rounds']
        # The control gets 3/4 labels right but misses the costly access ticket. The winner gets 2/4.
        self.assertEqual((report['baseline']['score'], first['control']['score'], first['challenger']['score']),
                         (5.5, 4.0, 1.5))
        self.assertEqual((first['winner'], first['rule_adopted']), ('challenger', True))
        self.assertEqual((second['winner'], second['challenger']['score'], second['rule_adopted']),
                         ('incumbent', 1.5, False))
        self.assertEqual((report['solver_instruction'], report['mutation_rule']), (WINNER, ACCESS_RULE))
        self.assertEqual((report['development']['score'], report['selection']['evaluation_call_id']),
                         (1.5, first['challenger']['call_id']))
        receipt, = [row['operation_result'] for row in result['events'] if row.get('operation_result')
                    and row['operation_result']['call_id'] == report['selection']['call_id']]
        self.assertEqual(receipt['data'], {'evaluation_call_id': first['challenger']['call_id'], 'instruction': WINNER})

        requests = [args[0] for args, _ in transport.call_args_list]
        self.assertCountEqual([(r.system, r.prompt) for r in requests if r.role == 'actor'],
                              [(s, text) for s in (SEED, CONTROL, WINNER, TIED) for text, _, _ in DEV_TICKETS])
        proposals = [(r.system, json.loads(r.prompt)) for r in requests if r.role == 'decision_maker']
        kinds = ('DRSI rule proposal', 'DRSI solver proposal', 'DRSI solver proposal')
        self.assertCountEqual([(system.splitlines()[0], data['incumbent']) for system, data in proposals],
                              [(kind, incumbent) for incumbent in (SEED, WINNER) for kind in kinds])
        history = [{'instruction': s, 'score': score, 'count': len(DEV_TICKETS), 'simulated': True}
                   for s, score in [(SEED, 5.5), (CONTROL, 4.0), (WINNER, 1.5)]]
        for system, data in proposals:
            with self.subTest(kind=system.splitlines()[0], incumbent=data['incumbent']):
                self.assertEqual(data['task_description'], TASK)
                self.assertEqual(data['metric'], {'name': METRIC.name, 'direction': 'minimize'})
                self.assertEqual(data['development_history'], {SEED: history[:1], WINNER: history}[data['incumbent']])
                self.assertNotRegex((system + ' ' + data['mutation_rule']).lower(),
                                    r'\b(math(?:ematics)?|aime|accuracy)\b|from 0 to 1')


if __name__ == '__main__':
    unittest.main()
