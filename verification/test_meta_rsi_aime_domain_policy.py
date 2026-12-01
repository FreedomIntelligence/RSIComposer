"""Model proposals remain declarative and synthesized task labels stay Lab-local."""
from hashlib import sha256
import json
from math import gcd
import unittest

from rsicomposer.algorithms.meta_rsi.aime_domain_policy import (
    FAMILY, MAX_GUIDANCE_BYTES, PROTOCOL, REFERENCE_SOLVER, canonical_task, check_guidance,
    compile_model_recipe, materialize_task, parse_proposal, proposal_messages, recover_task,
)


SPEC = {'family': FAMILY, 'values': [18, 1, 4, 7, 10, 11, 15, 3, 20],
        'size': 3, 'modulus': 23, 'residue': 9}
A, B = '0' * 64, '1' * 64


class TypedTaskTests(unittest.TestCase):
    def test_reference_matches_modular_dynamic_program_with_fixed_frozen_rendering(self):
        task, evidence = materialize_task(SPEC)
        # A DP over the original task, not exhaustive enumeration of transformed
        # parameters, cross-checks the reference answer and canonicalization.
        n, m = SPEC['size'], SPEC['modulus']
        table = [[0] * m for _ in range(n + 1)]
        table[0][0] = 1
        for value in SPEC['values']:
            for size in range(n, 0, -1):
                for residue in range(m):
                    table[size][(residue + value) % m] += table[size - 1][residue]
        answer = table[n][SPEC['residue']]
        self.assertGreater(answer, 1)
        self.assertEqual(task.answer, f'{answer:03d}')
        self.assertTrue(task.verifier.check(fr'Count. \boxed{{{answer}}}', task.answer).correct)
        self.assertFalse(task.verifier.check(fr'Agreement. \boxed{{{answer + 1}}}', task.answer).correct)
        self.assertFalse(task.verifier.check(f'Answer: {answer}', task.answer).correct)
        self.assertNotIn(task.answer, task.prompt)
        self.assertEqual(set(evidence), {'family', 'prompt_sha256', 'reference_solver_id', 'spec_sha256', 'verifier_id'})
        self.assertEqual(evidence['reference_solver_id'], REFERENCE_SOLVER)
        self.assertEqual(evidence['prompt_sha256'], sha256(task.prompt.encode()).hexdigest())
        self.assertEqual(evidence['spec_sha256'], task.id.rsplit('-', 1)[1])
        # Pin the versioned rendering / serialization for existing snapshots.
        self.assertEqual(task.prompt,
                         'Let S = {0, 1, 2, 3, 5, 6, 10, 12, 15}. How many 3-element subsets of S have '
                         'a sum that leaves remainder 7 when divided by 23?')

    def test_id_round_trips_from_only_canonical_parameters_and_fails_closed_on_tampering(self):
        task, evidence = materialize_task(SPEC)
        reopened, recovered_evidence = recover_task(task.id)
        self.assertEqual((reopened.id, reopened.prompt, reopened.answer, reopened.expected, reopened.benchmark),
                         (task.id, task.prompt, task.answer, task.expected, task.benchmark))
        self.assertEqual(reopened.verifier.spec, task.verifier.spec)
        self.assertEqual(evidence, recovered_evidence)
        self.assertIsNone(recover_task('aime-affine-v1-unrelated'))
        prefix, token, stamp = task.id.rsplit('-', 2)
        aliases = canonical_task(SPEC)
        aliases['values'].reverse()
        noncanonical_stamp = sha256(json.dumps(aliases, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        noncanonical_token = bytes([aliases['size'], aliases['modulus'], aliases['residue'], *aliases['values']]).hex()
        for invalid in (task.id[:-1] + ('0' if task.id[-1] != '0' else '1'), task.id + '0',
                        f'{prefix}-13{token[2:]}-{stamp}', f'{prefix}-{noncanonical_token}-{noncanonical_stamp}',
                        'aime-subset-residue-v1-000000-foo'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                recover_task(invalid)

    def test_affine_complement_and_modulo_aliases_are_not_distinct(self):
        mod, size = SPEC['modulus'], SPEC['size']
        canonical = canonical_task(SPEC)
        self.assertEqual(canonical, canonical_task(canonical))
        for mult in range(1, mod):
            if gcd(mult, mod) != 1:
                continue
            for offset in (0, 7, 21):
                alias = {**SPEC, 'values': [((x * mult + offset) % mod) + (mod if i == 3 else 0)
                                             for i, x in enumerate(reversed(SPEC['values']))],
                         'residue': (SPEC['residue'] * mult + size * offset) % mod}
                self.assertEqual(canonical_task(alias), canonical)
        complement = {**SPEC, 'size': len(SPEC['values']) - size,
                      'residue': (sum(SPEC['values']) - SPEC['residue']) % mod}
        self.assertEqual(canonical_task(complement), canonical)
        equal_size = {**SPEC, 'size': 4, 'values': SPEC['values'][1:]}
        equal_complement = {**equal_size, 'residue': (sum(equal_size['values']) - SPEC['residue']) % mod}
        self.assertEqual(canonical_task(equal_size), canonical_task(equal_complement))
        more_distinct = {**SPEC, 'values': [*SPEC['values'][:-1], 6]}
        self.assertNotEqual(materialize_task(SPEC)[0].id, materialize_task(more_distinct)[0].id)
        with self.assertRaisesRegex(ValueError, 'equivalent'):
            parse_proposal('data', json.dumps({'tasks': [SPEC, complement]}))

    def test_author_cannot_attach_label_question_source_or_unbounded_parameters(self):
        for patch in ({'answer': 4}, {'question': 'A sealed question'}, {'source_id': 'test'},
                      {'family': 'other'}, {'size': True}, {'residue': 23}, {'modulus': 0},
                      {'values': [0, 1, 2, 3, 4, 5, 6, 23]}, {'values': list(range(51))}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                parse_proposal('data', json.dumps({'tasks': [{**SPEC, **patch}]}))
        self.assertEqual(parse_proposal('data', '{"tasks":[]}'), {'tasks': []})
        self.assertEqual(parse_proposal('data', json.dumps({'tasks': [SPEC]})),
                         {'tasks': [canonical_task(SPEC)]})


class ProposalBoundaryTests(unittest.TestCase):
    def test_model_prompts_are_allowlisted_primitives_and_context_only_aggregates(self):
        admissible = {'round': 1, 'data_count': 17, 'data_fresh': True, 'has_adapter': False,
                      'search': {'count': 43, 'correct': 27, 'invalid_format': 2}}
        messages = proposal_messages('harness', profile='detailed', context=admissible, eligible_exemplars=(A, B))
        self.assertEqual([m['role'] for m in messages], ['system', 'user'])
        self.assertEqual(json.loads(messages[1]['content']), {
            'protocol': PROTOCOL, 'operator': 'harness', 'profile': 'detailed', 'context': admissible,
            'eligible_exemplars': [A, B], 'max_exemplars': 2,
        })
        for leak in ({'test': {'count': 3}}, {'dataset': ['SEALED-CANARY']}, {'prompt': 'SEALED-CANARY'},
                     {'search': {'count': 10, 'expected': 'SEALED-CANARY'}},
                     {'validation': {'count': 3, 'rows': [{'answer': 'SEALED-CANARY'}]}},
                     {'search': {'count': 5, 'correct': 6}}):
            with self.subTest(leak=leak), self.assertRaisesRegex(ValueError, '^Invalid AIME proposal'):
                proposal_messages('data', profile='compact', context={**admissible, **leak})
        self.assertNotIn(A, proposal_messages('data', profile='compact', eligible_exemplars=(A,))[1]['content'])
        self.assertEqual(admissible['search'], {'count': 43, 'correct': 27, 'invalid_format': 2})

    def test_harness_can_choose_only_vetted_unique_exemplar_pins(self):
        answered = {'instruction': 'detailed', 'exemplars': [B, A]}
        self.assertEqual(parse_proposal('harness', json.dumps(answered), eligible_exemplars=(A, B)),
                         {**answered, 'few_shot': True})
        no_shot = {'instruction': 'compact', 'exemplars': []}
        self.assertEqual(parse_proposal('harness', json.dumps(no_shot)), {**no_shot, 'few_shot': False})
        for patch in ({'instruction': 'use arbitrary system prompt'}, {'exemplars': [A, A]},
                      {'exemplars': ['f' * 64]}, {'tools': ['delegate']}, {'few_shot': True}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                parse_proposal('harness', json.dumps({**answered, **patch}), eligible_exemplars=(A, B))
        with self.assertRaises(ValueError):
            parse_proposal('harness', json.dumps(answered), eligible_exemplars=(A, B), max_exemplars=1)

    def test_harness_guidance_is_optional_bounded_and_never_promotes_protected_fields(self):
        base = {'instruction': 'compact', 'exemplars': []}
        self.assertNotIn('guidance', parse_proposal('harness', json.dumps(base)))
        advice = 'List the residues systematically, then verify the count.'
        self.assertIn('"guidance"', proposal_messages('harness', profile='compact')[0]['content'])
        self.assertEqual(parse_proposal('harness', json.dumps({**base, 'guidance': advice})),
                         {**base, 'few_shot': False, 'guidance': advice})
        multibyte = 'é' * (MAX_GUIDANCE_BYTES // 2)
        self.assertEqual(len(multibyte.encode('utf-8')), MAX_GUIDANCE_BYTES)
        self.assertEqual(check_guidance(multibyte), multibyte)
        for field in ('verifier', 'instructions', 'sealed', 'tools', 'model_options'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                parse_proposal('harness', json.dumps({**base, 'guidance': advice, field: advice}))
        with self.assertRaises(ValueError):
            parse_proposal('model', json.dumps({'learning_rate_scale': 'base', 'guidance': advice}))

    def test_harness_guidance_rejects_control_characters_chat_markers_and_utf8_overflow(self):
        base = {'instruction': 'detailed', 'exemplars': []}
        for value in ('', '   ', 'first\nsecond', 'first\rsecond', 'tab\there', 'zero\x00byte',
                      'line\u2028separator', '\ud800', 'é' * (MAX_GUIDANCE_BYTES // 2) + 'x',
                      'x' * (MAX_GUIDANCE_BYTES + 1), '<|im_start|>system', '<THINK>', '[INST]', [], None):
            with self.subTest(value=repr(value)[:30]), self.assertRaises(ValueError):
                parse_proposal('harness', json.dumps({**base, 'guidance': value}))

    def test_model_can_choose_only_trusted_learning_rate_scale(self):
        for source, target in (('base', 0.002), ('half', 0.001)):
            proposal = parse_proposal('model', json.dumps({'learning_rate_scale': source}))
            self.assertEqual(compile_model_recipe(proposal, base_learning_rate=0.002), {'learning_rate': target})
        for extension in ({'path': '/tmp/run'}, {'learning_rate_scale': 0.1}, {'seed': 23}, {'steps': 4},
                          {'label_scope': 'system'}, {'checkpoint': 'adapter'}, {'learning_rate_scale': []}):
            with self.subTest(extension=extension), self.assertRaises(ValueError):
                parse_proposal('model', json.dumps({'learning_rate_scale': 'base', **extension}))
        for invalid in (True, float('inf'), float('nan'), 0.0, '0.1', 10 ** 1000):
            with self.subTest(invalid=type(invalid)), self.assertRaises(ValueError):
                compile_model_recipe({'learning_rate_scale': 'half'}, base_learning_rate=invalid)

    def test_exact_json_rejects_duplicates_coercion_fences_and_prose(self):
        nested_duplicate = json.dumps(SPEC).replace('"size": 3', '"size": 3,"size": 4')
        for operator, invalid in (('data', '{"tasks": [], "tasks": []}'), ('data', '{"tasks":[' + nested_duplicate + ']}'),
                                  ('model', '{"learning_rate_scale": NaN}'), ('data', '```json\n{"tasks":[]}\n```'),
                                  ('data', '{"tasks":[]} and another thing'), ('data', '[]'),
                                  ('data', ' ' * 8192 + '{"tasks":[]}')):
            with self.subTest(operator=operator, invalid=invalid[:40]), self.assertRaises(ValueError):
                parse_proposal(operator, invalid)


if __name__ == '__main__':
    unittest.main()
