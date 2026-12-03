"""Run the CLI with a four-ticket development fixture and deterministic mock models.

    PYTHONPATH=src python -m unittest verification.test_drsi_task_context
"""
from contextlib import redirect_stdout
from dataclasses import asdict
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsicomposer.algorithms.shared.search_registry import SearchRegistry
from rsicomposer.api import GenerationRequest, GenerationResponse, LabToolError, MetricSpec, OperationResult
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


class TicketLab(SearchRegistry):
    """Test-only artifact-search/v1 Lab built on the shared registry. Each evaluation scores every labeled ticket."""
    search_splits = ('dev',)
    sealed_split = None

    def __init__(self, context, config):
        self._search_init()
        self.models = context.models
        self.actor = context.roles['actor']

    def describe(self):
        return self._search_specs()

    def primary_metric(self):
        return METRIC

    def _candidate_id(self, candidate):
        if not isinstance(candidate, dict) or set(candidate) != {'instruction'} or not candidate['instruction'].strip():
            raise LabToolError('Expected one routing instruction')
        return sha256(candidate['instruction'].encode()).hexdigest()

    def execute(self, call):
        request = call.arguments
        if call.name in ('register', 'select'):
            values = self._register(request) if call.name == 'register' else self._select(request)
            return OperationResult(f'Ticket {call.name}', (), False, data=values)
        if call.name != 'evaluate' or request['split'] != 'dev':
            raise LabToolError('Expected evaluation on the ticket development split')
        instruction = self._candidate(request)['instruction']
        tickets = [DEV_TICKETS[i] for i in self._indices(request, len(DEV_TICKETS))]
        responses = [self.models.generate(GenerationRequest('actor', self.actor, text, system=instruction))
                     for text, _, _ in tickets]
        lost = [0 if response.text.strip() == queue else cost
                for (_, queue, cost), response in zip(tickets, responses, strict=True)]
        self._record_baseline(request)
        return OperationResult('Scored ticket routing', (), any(r.simulated for r in responses), data={
            'valid': True, 'scored': True, 'scores': lost, 'trace_refs': [], 'feedback': [f'{m} minutes lost' for m in lost],
            'quality_metrics': {METRIC.name: sum(lost) / len(lost)}})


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
        winner_id = sha256(WINNER.encode()).hexdigest()
        self.assertEqual((first['challenger']['candidate_id'], report['selection']['candidate_id']), (winner_id, winner_id))
        receipt, = [row['operation_result'] for row in result['events'] if row.get('operation_result')
                    and row['operation_result']['call_id'] == report['selection']['call_id']]
        self.assertEqual(receipt['data'], {'candidate_id': winner_id})
        assembly = json.loads((root / 'run' / 'module_assembly.json').read_text())
        self.assertEqual(assembly['lab_profiles']['text']['profiles'], ['artifact-search/v1'])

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
