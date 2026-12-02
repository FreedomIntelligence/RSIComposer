"""Drive one model-driven MetaRSI proposal on a Lab directly, playing the Controller's part.

The requests are built from the Lab's `prepare` brief with authoring.py alone, and each is decoded through the
Lab's `lab` backend transport (_ServedEngine.generate), exactly as the Host serves the Controller's model calls.
The Lab itself must decode nothing inside `prepare`, `gate_authored` or `propose`. A paper Harness or Model
proposal is screened as the Controller screens it (harness_search.py), with the Lab's register, derive and
evaluate operations.
"""
from dataclasses import replace
import json
from unittest.mock import patch

from rsicomposer.api import ArtifactRef, GenerationRequest, OperationCall
from rsicomposer.algorithms.meta_rsi import authoring, harness_search
from rsicomposer.algorithms.meta_rsi.engine import POLICY_MAX_NEW_TOKENS, digest
from rsicomposer.algorithms.meta_rsi.model_controller import MAX_GATES


def split(lab, operator):
    return ({'split': 'train'} if operator == 'data' else
            {'split': 'search'} if operator == 'harness' and lab.paper_kernel is not None else {})


def prepare(lab, args):
    with patch.object(lab, '_policy_completion', side_effect=AssertionError('prepare decoded a reply')):
        return lab.execute(OperationCall('prepare', {**args, **split(lab, args['operator'])})).data


def decode(lab, parent, messages, seed):
    """One model call with the parent's weights, through the transport the Host uses (an adapter must have
    been activated, as host.admit_model does)."""
    served, weights = lab._served, lab._candidate(parent)['model']['checkpoint']
    model = served.base if weights is None else replace(served.base, revision=weights)
    return served.generate(GenerationRequest(
        'decision_maker', model, '', messages=tuple(messages), max_output_tokens=POLICY_MAX_NEW_TOKENS,
        temperature=0., seed=seed, enable_thinking=False)).text


def screen(lab, args, search, gated, *, memory=None):
    """The Controller's screen of a gated paper Harness or Model proposal, on the Lab's own operations.

    Returns the `propose` extras (shards, chosen, screen) and the outcome; `memory` holds the Controller's
    Harness search memory ({'scores', 'origins'}), updated with a winner."""
    facts = {'registered': {}, 'evaluations': {}, 'derived': {}}
    while True:
        if args['operator'] == 'harness':
            result = harness_search.screen(search, [row['proposals'] for row in gated['shards']] if gated else [], facts)
        else:
            result = harness_search.recipe_screen(args['parent'], args, gated['portfolio'], facts)
        if 'outcome' in result:
            break
        operation = result['need']
        with patch.object(lab, '_policy_completion', side_effect=AssertionError('a screen decoded a reply')):
            data = lab.execute(OperationCall(operation['name'], operation['arguments'])).data
        arguments = operation['arguments']
        if operation['name'] == 'register':
            facts['registered'][digest(arguments['candidate']['harness'])] = {
                key: data[key] for key in ('candidate_id', 'valid', 'size', 'revision')}
        elif operation['name'] == 'derive':
            facts['derived'][digest(arguments['change']['recipe'])] = {
                key: data[key] for key in ('candidate_id', 'checkpoint')}
        else:
            facts['evaluations'][harness_search._key(arguments['candidate_id'], arguments['indices'])] = (
                harness_search.observations(data['scores'], data['feedback']))
    outcome = result['outcome']
    if memory is not None and args['operator'] == 'harness' and outcome['chosen'] is not None:
        memory['scores'][outcome['chosen']] = outcome['score']
        memory['origins'][outcome['revision']] = outcome['origins']
    extras = {'chosen': outcome['chosen'], 'screen': outcome['screen']}
    if args['operator'] == 'harness':
        extras['shards'] = [{key: shard[key] for key in ('cause', 'indices', 'removable_entries')}
                            for shard in search['shards']]
    return extras, outcome


def author(test, lab, args, *, memory=None):
    """`prepare`, every authored request, the `gate_authored` reports of paper Data drafts, the screen of a paper
    Harness or Model proposal, then `propose`.

    Returns the propose receipt, the brief, and the stages of each `gate_authored` report."""
    brief = prepare(lab, args)
    memory = {'scores': {}, 'origins': {}} if memory is None else memory
    seed, parent = args['round'], args['parent']
    authored, drafts = {}, {}

    def ask(kind, binding, messages):
        if binding not in authored:
            authored[binding] = {'kind': kind, 'response': decode(lab, parent, messages, seed)}
        return authored[binding]['response']

    def review(entry):
        item = json.loads(lab.artifacts.read(ArtifactRef(**entry['ref'])))
        test.assertEqual(digest(item), entry['item_sha256'])
        messages = authoring.quality_messages(item)
        return ask('quality', authoring.quality_pin(brief['candidate_id'], seed, messages), messages)

    op, paper = args['operator'], lab.paper_kernel is not None
    approved = [authoring.review_approved(review(entry)) for entry in brief.get('review_items', ())]
    wanted = (authoring.data_proposal_requested(brief, approved) if paper and op == 'data' else
              brief['fresh_original_failures'] and not brief['capacity_reached'] if op == 'data' else
              brief['context']['data_fresh'] if op == 'model' else True)
    search = (harness_search.plan(brief, args, scores=memory['scores'], origins=memory['origins'])
              if paper and op == 'harness' else None)
    for shard in (search['shards'] if search else [None]) if wanted else ():
        view = shard['view'] if shard else None
        diagnosis = directive = None
        if paper:
            messages = authoring.diagnosis_messages(brief, args, view)
            raw = ask('diagnosis', authoring.diagnosis_binding(messages, seed), messages)
            diagnosis = authoring.diagnosis_record(brief, args, raw, view)
            if shard and not diagnosis['accepted']:
                continue
        gap = ({'harness_shard': view, 'removable_entries': shard['removable_entries']} if shard else
               brief['public_gap'] if op == 'data' else None)
        if paper and op == 'data':
            directive = authoring.compose_directive(brief['evidence']['train'], brief['experience_sha256'],
                                                    brief['train_protocol_id'], diagnosis)
            if directive is None:
                continue
        messages = authoring.domain_messages(brief, args, gap=gap, diagnosis=diagnosis, directive=directive)
        raw = ask('proposal', authoring.domain_binding(args, brief['train_protocol_id'], messages), messages)
        if paper and op == 'data':
            try:
                drafts = authoring.authored_drafts(authoring.paper_data_proposal(
                    brief['bounds'], authoring.cap_response('proposal', raw)))
            except ValueError:
                pass
    extra = {'prepare_id': brief['prepare_id'], 'authored': authored}
    if paper and op in ('harness', 'model'):
        gated = None
        if (search['shards'] if search else wanted):
            shards = ({'shards': [{key: shard[key] for key in ('cause', 'indices', 'removable_entries')}
                                  for shard in search['shards']]} if search else {})
            with patch.object(lab, '_policy_completion', side_effect=AssertionError('gate_authored decoded')):
                gated = lab.execute(OperationCall('gate_authored', {**args, **extra, **shards})).data
        if search or gated is not None and gated['portfolio'] is not None:
            extra.update(screen(lab, args, search, gated, memory=memory)[0])
    stages = []
    while drafts:
        test.assertLess(len(stages), MAX_GATES)
        with patch.object(lab, '_policy_completion', side_effect=AssertionError('gate_authored decoded')):
            gated = lab.execute(OperationCall('gate_authored', {**args, **extra})).data
        stages.append([entry['stage'] for entry in gated['authored_specs']])
        before = len(authored)
        for entry in gated['authored_specs']:
            if entry['stage'] == 'needs_review':
                review(entry['review_item'])
            elif entry['stage'] == 'needs_revision':
                messages = authoring.revision_messages(drafts[entry['spec_sha256']])
                ask('revision', authoring.revision_binding(brief['candidate_id'], messages, seed), messages)
        if len(authored) == before:
            break
    with patch.object(lab, '_policy_completion', side_effect=AssertionError('propose decoded a reply')):
        receipt = lab.execute(OperationCall('propose', {**args, **extra})).data
    test.assertEqual((receipt['authored_superseded'], receipt['authored_unused']), ([], []))
    test.assertEqual(set(receipt['authored_sha256']), set(authored))
    return receipt, brief, stages
