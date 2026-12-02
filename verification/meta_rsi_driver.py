"""Drive one model-driven MetaRSI proposal on a Lab directly, playing the Controller's part.

The requests are built from the Lab's `prepare` brief with authoring.py alone, and each is decoded through the
Lab's `lab` backend transport (_ServedEngine.generate), exactly as the Host serves the Controller's model calls.
The Lab itself must decode nothing inside `prepare`, `gate_authored` or `propose`.
"""
from dataclasses import replace
import json
from unittest.mock import patch

from rsicomposer.api import ArtifactRef, GenerationRequest, OperationCall
from rsicomposer.algorithms.meta_rsi import authoring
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


def author(test, lab, args):
    """`prepare`, every authored request, the `gate_authored` reports of paper Data drafts, then `propose`.

    Returns the propose receipt, the brief, and the stages of each `gate_authored` report."""
    brief = prepare(lab, args)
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
    for shard in (brief['shards'] if 'shards' in brief else [None]) if wanted else ():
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
