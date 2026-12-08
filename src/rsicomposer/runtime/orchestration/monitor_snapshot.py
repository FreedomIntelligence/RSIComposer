"""Publish the reported facts of one RSIComposer run in the Monitor snapshot protocol."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import monotonic
import warnings
from uuid import uuid4

from rsicomposer.runtime.observation import Observations, activate, current_observations
from rsicomposer.runtime.observation.facts import observation_id, token
from rsicomposer.runtime.observation.journal import ObservationJournal
from rsicomposer.runtime.orchestration.gpu_telemetry import GpuSampler
from rsicomposer.runtime.storage.files import atomic_write, json_bytes


PUBLIC_ID = re.compile(r'[\w.-]{1,200}\Z')
SETTING_FIELDS = {'method', 'seed', 'rounds', 'plain_rounds', 'warmup_steps', 'max_seconds',
                  'max_decision_steps', 'dev_count', 'test_count', 'train_count', 'search_count',
                  'validation_count', 'model_id', 'condition', 'candidates_per_round', 'minibatch_size',
                  'learning_rate', 'global_batch', 'max_length'}
METRIC_GROUPS = ('quality_metrics', 'training_metrics', 'execution_metrics', 'collection')
CONTRACT = json.loads(Path(__file__).with_name('monitor_contract.json').read_text())
LIMITS = {'decisions': CONTRACT['max_rows'], 'evaluations': CONTRACT['max_rows'], 'samples': CONTRACT['max_samples'],
          'artifacts': CONTRACT['max_artifacts'], 'metric_points': CONTRACT['max_metric_points'],
          'logs': CONTRACT['max_logs'], 'observation_events': CONTRACT['max_observation_events'],
          'controller_decisions': CONTRACT['max_rows']}
VERSION_LIMITS = {'versions': CONTRACT['max_rows'], 'version_selections': CONTRACT['max_rows']}
MAX_DEVICES, MAX_DEVICE_SAMPLES = CONTRACT['max_devices'], CONTRACT['max_device_samples']
# Shed the bulkiest history first when a snapshot would exceed what the monitor accepts.
SHED_ORDER = ('metric_points', 'samples', 'logs', 'events', 'versions', 'version_selections', 'observation_events',
              'controller_decisions', 'devices')


def now():
    return datetime.now(timezone.utc).isoformat()


def numeric(value):
    return type(value) is int and abs(value) <= 2**53 or type(value) is float and math.isfinite(value)


def numeric_fields(values):
    if not isinstance(values, dict):
        return {}
    return {key: value for key, value in values.items()
            if isinstance(key, str) and re.fullmatch(r'[\w./-]{1,100}', key) and numeric(value)}


def device_key(uuid):
    """A stable, anonymous name for one physical GPU, so the Monitor can tell runs that read the same device."""
    return sha256(uuid.encode()).hexdigest()[:16] if isinstance(uuid, str) and uuid.strip() else None


def device_key_valid(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{16}', value) is not None


def device_history(value):
    """Well-formed GPU rows of an earlier snapshot's `devices` block, for a resumed run."""
    gpus = value.get('gpus') if isinstance(value, dict) else None
    rows = {}
    for gpu in gpus if isinstance(gpus, list) else ():
        if (isinstance(gpu, dict) and type(gpu.get('index')) is int and 0 <= gpu['index'] <= 2**53
                and gpu['index'] not in rows and isinstance(gpu.get('name'), str) and 0 < len(gpu['name']) <= 100
                and type(gpu.get('memory_total_mib')) is int and gpu['memory_total_mib'] >= 0
                and isinstance(gpu.get('samples'), list)):
            rows[gpu['index']] = {key: gpu[key] for key in ('index', 'name', 'memory_total_mib', 'device_key')
                                  if key in gpu and (key != 'device_key' or device_key_valid(gpu[key]))} | {'samples': [
                list(sample) for sample in gpu['samples'][-MAX_DEVICE_SAMPLES:]
                if isinstance(sample, list) and len(sample) == 4 and all(numeric(v) for v in sample[:3])
                and (sample[3] is None or numeric(sample[3]))]}
    return list(rows.values())[:MAX_DEVICES]


HOST_SEALED_PHASES = ('host_finish', 'host_monitor')


def attribute(row):
    """Who executed an operation row: a Lab, or the Host (its capabilities and sealed evaluations)."""
    name = row.get('operation')
    name = name if isinstance(name, str) else ''
    alias = name.split('.', 1)[0] if '.' in name else None
    if row.get('phase') in HOST_SEALED_PHASES:
        row['actor'] = 'host'
    elif name.startswith('host.'):
        row['actor'], alias = 'host', None
    elif alias:
        row['actor'] = 'lab'
    else:
        return
    if alias and PUBLIC_ID.fullmatch(alias):
        row['lab'] = alias


def public_settings(framework, config):
    method = framework.get('method') if isinstance(framework, dict) else None
    method = method if isinstance(method, dict) else {}
    settings = {'method': method.get('name'), 'max_decision_steps': config.max_decision_steps}
    roles = getattr(config, 'roles', {})
    model = roles.get('actor') or roles.get('decision_maker')
    if model is not None:
        settings['model_id'] = model.model_id
    method_config = method.get('config', {})
    if isinstance(method_config, dict):
        controller = method_config.get('controller')
        labs = method_config.get('labs')
        lab = None
        if isinstance(labs, dict):
            lab = labs.get(method.get('name'))
            if not isinstance(lab, dict) and len(labs) == 1:
                lab = next(iter(labs.values()))
        parameters = controller.get('parameters') if isinstance(controller, dict) else None
        data = lab.get('data') if isinstance(lab, dict) else None
        for source in (method_config, controller, lab, parameters, data):
            if isinstance(source, dict):
                for key in SETTING_FIELDS - {'method'}:
                    if key in source:
                        settings[key] = source[key]
                counts = source.get('counts')
                if isinstance(counts, dict):
                    for split in ('train', 'dev', 'test'):
                        if numeric(counts.get(split)):
                            settings[f'{split}_count'] = counts[split]
    return settings



def add_gpu_sample(samples, sample):
    """Append one reading. A full window merges neighbouring readings in pairs instead of dropping the oldest,
    so the block keeps spanning the whole run: recent readings stay fine, earlier ones become coarser.
    A merged reading sits at the mean time with mean utilization and power and the higher memory, so peaks survive."""
    samples = [*samples, sample]
    if len(samples) <= MAX_DEVICE_SAMPLES:
        return samples

    def mean(x, y):
        return None if x is None or y is None else round((x + y) / 2, 3)

    def peak(x, y):
        return y if x is None else x if y is None else max(x, y)

    merged = [[mean(a[0], b[0]), mean(a[1], b[1]), peak(a[2], b[2]), mean(a[3], b[3])]
              for a, b in zip(samples[0:-1:2], samples[1::2])]
    if len(samples) % 2:
        merged.append(samples[-1])
    return merged

class RunSnapshot:
    def __init__(self, root, engine_id, objective, *, settings=None, simulated=None, parent_id=None, probes=(), metrics=None):
        self.root = Path(root).resolve()
        self.clock = monotonic()
        self.started_at = now()
        self.data = {key: [] for key in LIMITS}
        self.data.update(schema_version=1, run_id=self.root.name, engine_run_id=engine_id,
                         experiment_name=self.root.name, objective=objective[:1000],
                         started_at=self.started_at, status='starting', resources={},
                         config={key: val for key, val in (settings or {}).items()
                                 if key in SETTING_FIELDS and (numeric(val) or isinstance(val, str) and PUBLIC_ID.fullmatch(val))})
        if type(simulated) is bool:
            self.data['simulated'] = simulated
        if parent_id:
            self.data['parent_run_id'] = parent_id
        self.stages = {}
        self.current_id = None
        self.log_offsets = {}
        self.seen_evaluations = set()
        self.io_failed = False
        self.incomplete = False
        self.journal = ObservationJournal(self.root, engine_id, probes)
        self.lab_metrics = metrics or {}
        self._publish_deferred = False
        self._needs_publish = False
        self._host_model_calls = False

    def continue_history(self):
        path = self.root / 'monitor.json'
        if path.is_symlink() or not path.is_file():
            return
        try:
            with path.open('rb') as file:
                payload = file.read(CONTRACT['max_bytes'] + 1)
            if len(payload) > CONTRACT['max_bytes']:
                return
            previous = json.loads(payload)
            json.dumps(previous, allow_nan=False)
        except (OSError, ValueError, RecursionError):
            return
        if (not isinstance(previous, dict) or type(previous.get('schema_version')) is not int
                or any(previous.get(key) != self.data[key]
                       for key in ('schema_version', 'run_id', 'engine_run_id'))):
            return

        # This is the previous public projection, independent of checkpoint state.
        for key, limit in (LIMITS | VERSION_LIMITS).items():
            rows = previous.get(key)
            if isinstance(rows, list):
                self.data[key] = [row for row in rows[-limit:] if isinstance(row, dict)]
        for key in ('started_at', 'experiment_name', 'observation_status'):
            if isinstance(previous.get(key), str):
                self.data[key] = previous[key]
        if type(previous.get('observation_dropped')) is int:
            self.data['observation_dropped'] = previous['observation_dropped']
        for key in ('config', 'resources', 'metric_definitions', 'history_window', 'budget'):
            if isinstance(previous.get(key), dict):
                self.data[key] = {**self.data.get(key, {}), **previous[key]}
        if type(previous.get('simulated')) is bool:
            self.data['simulated'] = previous['simulated']
        gpus = device_history(previous.get('devices'))
        if gpus:
            # The next reading of this invocation restates its own interval and source.
            interval, source = previous['devices'].get('interval_seconds'), previous['devices'].get('source')
            self.data['devices'] = {**({'interval_seconds': interval} if type(interval) is int and interval >= 0 else {}),
                                    **({'source': source} if source in ('CUDA_VISIBLE_DEVICES', 'resources') else {}),
                                    'gpus': gpus}
        self.stages = {row.get('call_id') or row['decision_id']: row for row in self.data.pop('decisions')
                       if isinstance(row.get('decision_id'), str) and isinstance(row.get('operation'), str)}
        for row in self.stages.values():
            attribute(row)
        current = previous.get('current')
        if isinstance(current, dict) and isinstance(current.get('decision_id'), str):
            ident = current.get('call_id') or current['decision_id']
            if ident in self.stages:
                self.current_id = ident
        self.seen_evaluations = {row['evaluation_id'] for row in self.data['evaluations']
                                 if isinstance(row.get('evaluation_id'), str)}
        workflow = previous.get('workflow')
        elapsed = workflow.get('elapsed_seconds') if isinstance(workflow, dict) else None
        if numeric(elapsed) and elapsed >= 0:
            self.clock -= elapsed

    def publish(self, status=None, *, force=False):
        if status is not None:
            self.data['status'] = status
        if not force and self._publish_deferred:
            self._needs_publish = True
            return
        self._needs_publish = False
        if self.incomplete:
            self.data['observation_status'] = 'degraded'
        self.data['updated_at'] = now()
        self.data['workflow'] = {'elapsed_seconds': round(monotonic() - self.clock, 3)}
        self.data['current'] = self.stages.get(self.current_id, {})
        payload = {**self.data, 'decisions': list(self.stages.values())}
        payload['jobs'] = [{'job_id': row['job_id'], **self.coordinates(row),
                            **{key: row[key] for key in ('status', 'step', 'total_steps', 'metrics') if key in row}}
                           for row in payload['decisions'][-LIMITS['decisions']:] if row.get('job_id')]
        payload['events'] = [{'timestamp': row['timestamp'], 'kind': row['source'], 'summary': row['message'],
                              'details': self.coordinates(row)} for row in self.data['logs'][-300:]]
        for key, limit in LIMITS.items():
            payload[key] = payload[key][-limit:]
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
        # The monitor rejects larger files outright; keep the newest half of bulky lists until it fits.
        # observations.jsonl still holds every metric point.
        def length(name):
            if name == 'devices':
                return max((len(gpu['samples']) for gpu in payload.get('devices', {}).get('gpus', ())), default=0)
            return len(payload.get(name, ()))
        while len(encoded) > CONTRACT['max_bytes']:
            key = max(SHED_ORDER, key=length)
            if length(key) < 2:
                break
            if key == 'devices':
                # Every GPU keeps its identity; only the older half of its samples goes.
                payload[key] = {**payload[key], 'gpus': [{**gpu, 'samples': gpu['samples'][len(gpu['samples']) // 2:]}
                                                         for gpu in payload[key]['gpus']]}
            else:
                payload[key] = payload[key][len(payload[key]) // 2:]
            payload['history_window'] = {'truncated': True}
            encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
        temporary = None
        try:
            with NamedTemporaryFile(mode='wb', dir=self.root, prefix='.monitor-', delete=False) as file:
                temporary = Path(file.name)
                file.write(encoded)
            os.replace(temporary, self.root / 'monitor.json')
            self.io_failed = False
        except OSError:
            self.data['observation_status'] = 'degraded'
            if not self.io_failed:
                warnings.warn('RSIMonitor could not publish this run snapshot', RuntimeWarning, stacklevel=2)
            self.io_failed = True
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    @staticmethod
    def coordinates(row):
        return {key: row[key] for key in ('decision_id', 'call_id') if row.get(key) is not None}

    def fact(self, payload, *, publish=True):
        try:
            row = self.journal.append(payload)
        except (OSError, ValueError, TypeError, KeyError, UnicodeError, RecursionError) as error:
            self.data['observation_status'] = 'degraded'
            if not getattr(self, '_journal_failed', False):
                self.log('Monitor journal could not record an event: ' + type(error).__name__,
                         source='observation', level='ERROR')
            self._journal_failed = True
            self.publish()
            return False
        if row is None:
            return False
        self._journal_failed = False
        events = self.data['observation_events']
        events.append(row)
        per_category = LIMITS['observation_events'] // len(CONTRACT['observation_categories'])
        matching = [index for index, event in enumerate(events) if event.get('category') == row['category']]
        for index in reversed(matching[:-per_category]):
            del events[index]
        del events[:-LIMITS['observation_events']]
        if publish:
            self.publish()
        return True

    def _fact(self, kind, *identity, scope='run', subject=None, call_id=None, links=None, fields=None):
        self.fact({'kind': kind, 'event_id': observation_id(kind, *identity), 'scope': scope,
                   'subject': subject, 'call_id': call_id, 'links': links or {}, 'fields': fields or {}},
                  publish=False)

    def version(self, version_id, *, label, round_index=None, parent_ids=None, source_decision_ids=()):
        if (not self._version_id(version_id) or not isinstance(label, str) or not label.strip()
                or len(label) > 100 or '/' in label or '\\' in label
                or (round_index is not None and (type(round_index) is not int or not 0 <= round_index <= 2**53))):
            return
        parents = self._version_refs(parent_ids, 8) if parent_ids is not None else None
        if parent_ids is not None and (parents is None or version_id in parents):
            return
        refs = self._version_refs(source_decision_ids, 24)
        rows = self.data.setdefault('versions', [])
        row = self._find_version(version_id)
        if row is None:
            row = {'version_id': version_id}
            rows.append(row)
        row['label'] = label
        if round_index is not None:
            row['round'] = round_index
        if parents is not None and 'parent_ids' not in row:
            row['parent_ids'] = parents
        if refs:
            row['source_decision_ids'] = refs
        del rows[:-VERSION_LIMITS['versions']]
        self.publish()

    def version_evaluation(self, version_id, evaluation_id):
        if self._version_id(version_id) and self._version_id(evaluation_id):
            self._fact('host.version_evaluated', version_id, evaluation_id, subject=version_id,
                       call_id=evaluation_id, links={'evaluates': [version_id]})
        row = self._find_version(version_id)
        if row is not None and self._version_id(evaluation_id):
            refs = row.setdefault('evaluation_ids', [])
            if evaluation_id not in refs:
                refs.append(evaluation_id)
                del refs[:-LIMITS['evaluations']]
        self.publish()

    def version_selection(self, version_id, step, *, scope='run', event_id=None, action='selected'):
        if (self._version_id(version_id) and token(scope) and action in ('kept', 'selected', 'applied')
                and type(step) is int and 0 <= step <= 2**53):
            event_id = event_id or observation_id('selection', scope, version_id, step, action)
            if not token(event_id):
                return
            self._fact('host.version_selected', event_id, scope=scope, subject=version_id,
                       links={action: [version_id]}, fields={'step': step, 'action': action})
            rows = self.data.setdefault('version_selections', [])
            if not any((row.get('scope'), row.get('event_id')) == (scope, event_id) for row in rows):
                rows.append({'version_id': version_id, 'step': step, 'scope': scope,
                             'event_id': event_id, 'action': action})
                del rows[:-VERSION_LIMITS['version_selections']]
            self.publish()

    def _find_version(self, version_id):
        return next((row for row in self.data.get('versions', ()) if row.get('version_id') == version_id), None)

    @staticmethod
    def _version_id(value):
        return isinstance(value, str) and PUBLIC_ID.fullmatch(value) is not None

    @classmethod
    def _version_refs(cls, values, limit):
        if isinstance(values, (list, tuple)) and len(values) <= limit and all(cls._version_id(v) for v in values):
            return list(dict.fromkeys(values))
        return None

    def log(self, message, *, decision_id=None, call_id=None, level='INFO', source='runner'):
        logs = self.data['logs']
        logs.append({'timestamp': now(), 'level': level, 'source': source,
                     'message': message, 'decision_id': decision_id,
                     **({'call_id': call_id} if call_id is not None else {})})
        del logs[:-LIMITS['logs']]

    def start(self, decision_id, operation, arguments=None, details=None, *, call_id=None):
        args = arguments if isinstance(arguments, dict) else {}
        ident = call_id or decision_id
        row = self.stages.setdefault(ident, {'decision_id': decision_id, 'started_at': now(),
                                          **({'call_id': call_id} if call_id is not None else {})})
        row.update(operation=operation, status='running')
        # What the decision maker said and which earlier decisions it builds on: the decision graph.
        details = details if isinstance(details, dict) else {}
        if isinstance(details.get('reason'), str) and details['reason'].strip():
            row['reason'] = details['reason'][:4000]
        for key in ('depends_on_decision_ids', 'source_decision_ids'):
            # An empty list is left out: the board reads any declared relation as "this run reports lineage".
            idents = [ident for ident in details.get(key) or () if isinstance(ident, str) and 0 < len(ident) <= 200][:100]
            if idents:
                row[key] = idents
        attempt, title = details.get('research_attempt_id'), details.get('research_attempt_title')
        if isinstance(attempt, str) and attempt.strip() and isinstance(title, str) and title.strip():
            row.update(research_attempt_id=attempt[:200], research_attempt_title=title[:500])
        row.pop('finished_at', None)
        for key in ('split', 'model', 'label', 'round'):
            value = args.get(key)
            if numeric(value) or isinstance(value, str) and PUBLIC_ID.fullmatch(value):
                row[key] = value
        if row.get('model') == 'base' and row.get('label') in ('baseline-dev', 'baseline-test'):
            row['round'] = 0
        if 'round' not in row and isinstance(row.get('model'), str):
            match = re.fullmatch(r'round-([0-9]{1,6})', row['model'])
            if match:
                row['round'] = int(match[1])
        if type(args.get('steps')) is int and args['steps'] > 0:
            row['total_steps'] = args['steps']
        attribute(row)
        self.current_id = ident
        self.log(operation + ' · started', **self.coordinates(row))
        self.publish()

    def observe_training(self, row, stage_id, *, publish=True):
        stage = self.stages.get(stage_id)
        step = row.get('step')
        values = {key: row[key] for key in ('completion_loss', 'learning_rate', 'tokens_per_second', 'grad_norm')
                  if numeric(row.get(key))}
        if not stage or type(step) is not int or step < 0 or not values or step > stage.get('total_steps', step):
            return
        if step < stage.get('step', 0) or (step, values) == (stage.get('step'), stage.get('metrics')):
            return
        stage['step'] = step
        stage['metrics'] = values
        self.add_points(values, step=step, **self.coordinates(stage))
        self._fact('host.measurement', stage_id, step, values, scope=stage_id, subject=stage_id,
                   call_id=stage.get('call_id'), fields={'step': step, 'metrics': values, 'source': 'trainer'})
        message = 'step=' + str(step) + ' ' + ' '.join(f'{key}={value}' for key, value in values.items())
        self.log(message, source='trainer', **self.coordinates(stage))
        if publish:
            self.publish()

    def read_training_log(self, path, stage_id=None):
        stage_id = stage_id or self.current_id
        if self.stages.get(stage_id, {}).get('operation', '').rsplit('.', 1)[-1] != 'train':
            return
        try:
            before = self.log_offsets.get(path, 0)
            with Path(path).open('rb') as file:
                file.seek(self.log_offsets.get(path, 0))
                while True:
                    line = file.readline(256 * 1024)
                    if not line.endswith(b'\n'):
                        break
                    self.log_offsets[path] = file.tell()
                    try:
                        row = json.loads(line)
                    except (ValueError, UnicodeError, RecursionError):
                        continue
                    if isinstance(row, dict):
                        self.observe_training(row, stage_id, publish=False)
            if self.log_offsets.get(path, 0) != before:
                self.publish()
        except OSError:
            pass

    def observe_metrics(self, values, *, step=None, definitions=None, decision_id=None, call_id=None, series=None):
        definitions = definitions or {}
        validated = {}
        for key, row in definitions.items():
            if (key not in values or not isinstance(row, dict)
                    or not isinstance(row.get('label'), str) or not 1 <= len(row['label']) <= 200
                    or row.get('unit') not in CONTRACT['metric_units']
                    or row.get('direction') not in CONTRACT['metric_directions']):
                raise ValueError('Invalid observation metric definition')
            validated[key] = {field: row[field] for field in ('label', 'unit', 'direction')}
        merged = {**self.data.get('metric_definitions', {}), **validated}
        for key, val in values.items():
            if merged.get(key, {}).get('unit') == 'percent' and not 0 <= val <= 1:
                raise ValueError('Percent observations must be ratios in [0, 1]')
        elapsed = round(monotonic() - self.clock, 3)
        observation_id = uuid4().hex
        scope = self.coordinates(self.stages.get(call_id or self.current_id, {})) if decision_id is None else {
            'decision_id': decision_id, **({'call_id': call_id} if call_id is not None else {})}
        records = [{'metric': key, 'value': val, 'timestamp': now(), 'elapsed_seconds': elapsed,
                    'observation_id': observation_id,
                    **({'step': step} if step is not None else {}),
                    **({'series': series} if series is not None else {}),
                    **scope}
                   for key, val in values.items()]
        # The snapshot is bounded; the append-only local journal retains all points.
        with (self.root / 'observations.jsonl').open('a', encoding='utf-8') as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        if validated:
            atomic_write(self.root / 'metric-definitions.json', json_bytes(merged))
            self.data['metric_definitions'] = merged
        self.data['metric_points'].extend(records)
        del self.data['metric_points'][:-LIMITS['metric_points']]

    def add_points(self, values, decision_id, *, call_id=None, **coordinates):
        if not values:
            return
        observations = current_observations()
        if observations is not None:
            observations.log(values, step=coordinates.get('step'), decision_id=decision_id, call_id=call_id)
            return
        points = self.data['metric_points']
        points.extend({'metric': key, 'value': val, 'decision_id': decision_id,
                       **({'call_id': call_id} if call_id is not None else {}),
                       'elapsed_seconds': round(monotonic() - self.clock, 3), **coordinates}
                      for key, val in values.items())
        del points[:-LIMITS['metric_points']]

    def add_artifact(self, artifact_id, kind, decision_id, *, call_id=None, **fields):
        if not isinstance(artifact_id, str) or not PUBLIC_ID.fullmatch(artifact_id):
            return
        artifacts = self.data['artifacts']
        if any(row['artifact_id'] == artifact_id and row['decision_id'] == decision_id
               and row.get('call_id') == call_id for row in artifacts):
            return
        artifacts.append({'artifact_id': artifact_id, 'kind': kind, 'decision_id': decision_id,
                          **({'call_id': call_id} if call_id is not None else {}), **fields})
        del artifacts[:-LIMITS['artifacts']]

    def report_samples(self, records, stage_id=None):
        row = self.stages.get(stage_id or self.current_id)
        if row is not None:
            self.add_samples(records, **self.coordinates(row))

    def add_samples(self, records, decision_id, *, call_id=None):
        samples = self.data['samples']
        for row in records:
            if not isinstance(row, dict):
                continue
            ident = row.get('id', row.get('index'))
            if type(ident) is int:
                ident = str(ident)
            if not isinstance(ident, str) or not PUBLIC_ID.fullmatch(ident):
                continue
            item = {'id': ident, 'decision_id': decision_id}
            for key in ('correct', 'parsed'):
                if type(row.get(key)) is bool:
                    item[key] = row[key]
            if 'correct' not in item and row.get('accuracy') in (0, 1) and numeric(row.get('accuracy')):
                item['correct'] = bool(row['accuracy'])
            for key in ('predicted', 'expected'):
                value = row.get(key)
                if isinstance(value, str) and re.fullmatch(r'-?[0-9./]{1,80}', value):
                    item[key] = value
            if len(item) > 2:
                if call_id is not None:
                    item['call_id'] = call_id
                samples.append(item)
        del samples[:-LIMITS['samples']]

    def evaluation_samples(self, evidence, **coordinates):
        if not isinstance(evidence, str):
            return
        try:
            candidate = Path(evidence).resolve(strict=True)
            if not candidate.is_relative_to(self.root) or candidate.name != 'scores.jsonl' or not candidate.is_file():
                return
            with candidate.open(encoding='utf-8') as file:
                records = []
                for _ in range(LIMITS['samples']):
                    line = file.readline(256 * 1024)
                    if not line or not line.endswith('\n'):
                        break
                    records.append(json.loads(line))
                self.add_samples(records, **coordinates)
            self.add_artifact(candidate.name, 'evaluation_scores', **coordinates)
        except (OSError, ValueError, RecursionError):
            pass

    def _evaluated(self, ident, row, data, scores, *, call_id, sealed=False, operation=None, version=None):
        """Record one scored receipt as an evaluation of the stage in ``row``, once per ident.

        ``version`` names the incumbent a Host monitor measurement measured.
        """
        if not scores or ident in self.seen_evaluations:
            return False
        self.seen_evaluations.add(ident)
        coordinates = self.coordinates(row)
        model = None if sealed else data.get('model')
        request = data.get('request') if isinstance(data.get('request'), dict) else {}
        split = row.get('split') or request.get('split') or data.get('split') or data.get('role')
        split = split if token(split) else None
        operation = operation if isinstance(operation, str) else row['operation']
        metric = self.lab_metrics.get(operation.split('.', 1)[0], {})
        metric = metric if isinstance(metric, dict) else {}
        subject = version if sealed else data.get('candidate_id') or model or request.get('candidate_id')
        subject = subject if token(subject) else ident
        monitor = {'monitor': True} if version is not None else {}
        benchmark = data.get('benchmark') or request.get('benchmark')
        benchmark = benchmark if token(benchmark) else None
        protocols = data.get('benchmarks')
        protocols = {name: ref for name, ref in protocols.items() if token(name)} if isinstance(protocols, dict) else {}
        if benchmark is None and len(protocols) == 1:
            benchmark = next(iter(protocols))
        measurements = {benchmark: scores}
        for name in protocols:
            prefix = name + '_'
            per_bench = {key.removeprefix(prefix): value for key, value in scores.items() if key.startswith(prefix)}
            if name != benchmark and per_bench:
                measurements[name] = per_bench
        if isinstance(data.get('by_benchmark'), dict):
            for name, result in data['by_benchmark'].items():
                if token(name) and isinstance(result, dict):
                    measurements[name] = numeric_fields(result.get('quality_metrics', result.get('metrics', result)))
        for name, values in measurements.items():
            if values:
                # A benchmark row may use a different scorer than the Lab's primary aggregate.
                primary = metric.get('name') if name == benchmark else None
                primary = primary if primary in values else None
                self._fact('host.evaluated', ident, name, scope=ident, subject=subject, call_id=call_id,
                           links={'evaluates': [subject]}, fields={'benchmark': name, 'split': split,
                               'model': model, 'metrics': values, 'protocol': protocols.get(name),
                               'scorer': metric.get('scorer') if primary else None,
                               'direction': metric.get('direction') if primary else None, 'primary_metric': primary,
                               **monitor})
        self.data['evaluations'].append({'evaluation_id': ident, **coordinates,
            'split': {'validation': 'dev', 'development': 'dev'}.get(split, split), 'benchmark': benchmark,
            'model': model if isinstance(model, str) and PUBLIC_ID.fullmatch(model) else row.get('model'),
            'label': row.get('label'), 'round': row.get('round'), 'timestamp': now(),
            'elapsed_seconds': round(monotonic() - self.clock, 3), 'metrics': scores,
            **({'version_id': subject, **monitor} if monitor else {})})
        return True

    def record(self, event):
        if not isinstance(event, dict):
            return
        decision = event.get('decision')
        if isinstance(decision, dict):
            self.record(decision)
        directive = event.get('directive') or {}
        receipt = event.get('operation_result') or event.get('feedback')
        progress = event.get('progress') or {}
        phase = event.get('phase')
        sealed = phase in HOST_SEALED_PHASES
        operation = event.get('operation') if sealed else None
        # A Host monitor measurement of an incumbent during the run; the final evaluation names none.
        version = event.get('version_id') if phase == 'host_monitor' and token(event.get('version_id')) else None
        if sealed:
            receipt = event.get('receipt')
            if not isinstance(operation, dict) or not isinstance(receipt, dict):
                return
        call_id = (receipt or {}).get('call_id') or progress.get('call_id')
        decision_id = event.get('decision_id') or directive.get('directive_id')
        if sealed:
            call_id = operation.get('call_id')
            decision_id = call_id
        ident = call_id or decision_id
        if not ident or not (receipt or progress or directive or event.get('job') or event.get('kind') == 'finished'):
            return
        if ident not in self.stages:
            if event.get('kind') == 'finished' and not (receipt or progress or directive or event.get('job')):
                return
            if event.get('kind') == 'waiting' and not (receipt or progress or directive):
                # A wait is a Controller decision (controller_decisions), not an operation: the job it waits
                # on is a Lab call with its own row or the Controller's own inference, which never returns
                # a receipt, so a row for it would stay running forever and crowd out real operations.
                return
            self.start(decision_id or ident, (operation or {}).get('name') or directive.get('strategy')
                       or event.get('kind') or 'operation', (operation or {}).get('arguments'), call_id=call_id)
        row = self.stages[ident]
        if sealed:
            row['phase'] = phase
            attribute(row)
        coordinates = self.coordinates(row)
        self.current_id = ident
        if isinstance(receipt, dict):
            already_closed = 'finished_at' in row
            status = receipt.get('status') or 'unknown'
            row.update(status=status, finished_at=row.get('finished_at') or now())
            for source, target in (() if sealed else (('summary', 'feedback_summary'), ('error', 'error'))):
                if isinstance(receipt.get(source), str) and receipt[source].strip():
                    row[target] = receipt[source][:4000]
            data = receipt.get('data') or {}
            grouped = {key: numeric_fields(data.get(key, receipt.get(key))) for key in METRIC_GROUPS}
            if sealed:
                grouped = {'quality_metrics': grouped['quality_metrics']}
            values = {key: value for group in grouped.values() for key, value in group.items()}
            row['metrics'] = {**row.get('metrics', {}), **values}
            if type(values.get('optimizer_steps')) is int:
                row['step'] = values['optimizer_steps']
            if not already_closed:
                self.add_points(values, **coordinates, **({'step': row['step']} if 'step' in row else {}))
                self.log(row['operation'] + ' · ' + status, **coordinates,
                         level='ERROR' if status == 'failed' else 'INFO')
                if not sealed:
                    execution = {**grouped['training_metrics'], **grouped['execution_metrics'], **grouped['collection']}
                    self._fact('host.operation', ident, status, scope=ident, subject=ident, call_id=call_id,
                               fields={'operation': row['operation'], 'status': status, 'metrics': execution})
            for artifact in (() if sealed else receipt.get('artifacts', receipt.get('artifact_refs', []))):
                if isinstance(artifact, dict):
                    kind = artifact.get('kind')
                    self.add_artifact(artifact.get('artifact_id'), kind if isinstance(kind, str) and PUBLIC_ID.fullmatch(kind) else 'artifact', **coordinates)
            model = None if sealed else data.get('model')
            if not sealed and data.get('checkpoint') and isinstance(model, str) and PUBLIC_ID.fullmatch(model):
                self.add_artifact(model, 'checkpoint', model=model, **coordinates)
            if not sealed and data.get('dataset') and grouped['collection']:
                self.add_artifact('accepted.jsonl', 'training_data', **coordinates)
            if status == 'completed' and not sealed and isinstance(data.get('evaluations'), list):
                # A nested run reports the scored receipts of its child run: each one is an
                # evaluation the child measured, shown under the operation that returned it.
                for nested in data['evaluations'][:LIMITS['evaluations']]:
                    if isinstance(nested, dict) and token(nested.get('call_id')):
                        self._evaluated(nested['call_id'], row, nested, numeric_fields(nested.get('quality_metrics')),
                                        call_id=call_id, operation=nested.get('operation'))
            if (status == 'completed'
                    and self._evaluated(ident, row, data, grouped['quality_metrics'], call_id=call_id, sealed=sealed,
                                        version=version)
                    and not sealed):
                self.evaluation_samples(data.get('evidence'), **coordinates)
            if receipt.get('simulated') is True:
                self.data['simulated'] = True
            execution = grouped.get('execution_metrics')
            if execution:
                self.data['resources']['latest_execution_metrics'] = execution
                self.data['resources'].update(coordinates)
        elif progress or event.get('job'):
            job = progress.get('job') or event.get('job') or {}
            observed = progress.get('job_progress') or {}
            if job.get('job_id'):
                row['job_id'] = job['job_id']
            for key in ('step', 'total_steps', 'elapsed_seconds'):
                if numeric(observed.get(key)):
                    row[key] = observed[key]
            values = numeric_fields(observed.get('metrics', progress.get('metrics')))
            if values and (row.get('metrics') != values or row.get('reported_step') != row.get('step')):
                row['metrics'], row['reported_step'] = values, row.get('step')
                self.add_points(values, **coordinates, **({'step': row['step']} if 'step' in row else {}))
        elif event.get('kind') == 'finished':
            row.update(status='completed', finished_at=now())
        self.publish()

    def observe_model_calls(self, attempted, limit, *, source='method'):
        if source == 'method':
            # Kept for older boards; budget.model_calls is the current field.
            self.data['resources'].update(model_calls_attempted=attempted, model_call_limit=limit)
        valid = (type(attempted) is int and 0 <= attempted <= 2**53
                 and (limit is None or type(limit) is int and 0 <= limit <= 2**53))
        # The host account counts every admitted provider attempt; a method's counter only fills in without it.
        if valid and (source == 'host' or not self._host_model_calls):
            self._host_model_calls = self._host_model_calls or source == 'host'
            self.data.setdefault('budget', {})['model_calls'] = {'attempted': attempted, 'limit': limit}

    def observe_decision_budget(self, used, limit):
        if type(used) is int and type(limit) is int and 0 <= used <= 2**53 and 0 < limit <= 2**53:
            self.data.setdefault('budget', {})['decision_steps'] = {'used': used, 'limit': limit}

    def controller_decision(self, decision_id, kind, *, reason='', call_ids=(), controller_version=None,
                            status='admitted', error=None, timestamp=None):
        if (not isinstance(decision_id, str) or not PUBLIC_ID.fullmatch(decision_id)
                or kind not in CONTRACT['decision_kinds'] or status not in ('admitted', 'rejected')
                or not isinstance(call_ids, (list, tuple))):
            return
        calls = list(dict.fromkeys(ident for ident in call_ids
                                   if isinstance(ident, str) and PUBLIC_ID.fullmatch(ident)))[:100]
        row = {'decision_id': decision_id, 'kind': kind, 'call_ids': calls,
               'timestamp': timestamp if isinstance(timestamp, str) and 0 < len(timestamp) <= 100 else now(),
               'status': status}
        if isinstance(reason, str) and reason.strip():
            row['reason'] = reason[:4000]
        if isinstance(controller_version, str) and controller_version.strip() and len(controller_version) <= 200:
            row['controller_version'] = controller_version
        if status == 'rejected' and isinstance(error, str) and error.strip():
            row['error'] = error[:1000]
        rows = self.data['controller_decisions']
        # Resume and replay report the same decision again; its identity keeps one row.
        index = next((index for index, item in enumerate(rows) if item.get('decision_id') == decision_id), None)
        if index is None:
            rows.append(row)
        else:
            rows[index] = {**row, 'timestamp': rows[index].get('timestamp', row['timestamp'])}
        del rows[:-LIMITS['controller_decisions']]
        self._fact('host.decision', decision_id, subject=decision_id if token(decision_id) else None,
                   links={'calls': calls} if calls else None,
                   fields={'kind': kind, 'status': status, 'controller_version': row.get('controller_version')})
        self.publish()

    def observe_devices(self, devices):
        self.data['resources']['allocated_gpu_count'] = len(devices)
        self.publish()

    def observe_gpus(self, interval, source, gpus):
        """One nvidia-smi reading of the run's GPUs, on the run clock that workflow.elapsed_seconds uses."""
        elapsed = round(monotonic() - self.clock, 3)
        known = {gpu['index']: gpu for gpu in self.data.get('devices', {}).get('gpus', ())}
        current = [{'index': gpu['index'], 'name': gpu['name'], 'memory_total_mib': gpu['memory_total_mib'],
                    'samples': add_gpu_sample(known.get(gpu['index'], {}).get('samples', ()),
                                              [elapsed, gpu['utilization_percent'], gpu['memory_used_mib'], gpu['power_w']])}
                   | ({'device_key': key} if (key := device_key(gpu.get('uuid'))) else {})
                   for gpu in gpus]
        indices = {gpu['index'] for gpu in current}
        rows = (current + [gpu for index, gpu in known.items() if index not in indices])[:MAX_DEVICES]
        # Replaced, never mutated: the observer thread may be encoding the previous block.
        self.data['devices'] = {'interval_seconds': interval, 'source': source,
                                'gpus': sorted(rows, key=lambda gpu: gpu['index'])}
        self.publish()

    def fail(self, exception_name):
        row = self.stages.get(self.current_id)
        status = 'cancelled' if exception_name == 'KeyboardInterrupt' else 'failed'
        if row and row.get('status') == 'running':
            row.update(status=status, finished_at=now())
        self.log('interrupted · ' + exception_name, level='ERROR', **self.coordinates(row or {}))
        self.publish(status)


def run_monitored(app, *, rounds, max_decision_steps, framework=None, experiment_name=None,
                  probe_paths=(), continue_history=False, parent_call_id=None):
    config = app.config
    identity = getattr(getattr(getattr(app, 'assembly', None), 'lab_execution', None), 'profile_identity', None)
    try:
        metrics = {alias: profile['primary_metric'] for alias, profile in identity().items()} if callable(identity) else {}
    except Exception as error:
        metrics = {}
        metric_error = type(error).__name__
    else:
        metric_error = None
    publisher = RunSnapshot(config.data_dir, config.run_id, config.objective,
                            settings=public_settings(framework, config), parent_id=config.parent_run_id,
                            probes=getattr(getattr(app, 'modules', None), 'observation_probes', ()), metrics=metrics)
    if continue_history:
        publisher.continue_history()
    if isinstance(experiment_name, str) and experiment_name.strip():
        publisher.data['experiment_name'] = experiment_name.strip()[:200]
    if isinstance(parent_call_id, str) and PUBLIC_ID.fullmatch(parent_call_id):
        publisher.data['parent_call_id'] = parent_call_id  # the parent operation that started this nested run
    if max_decision_steps is not None:
        publisher.data['config']['max_decision_steps'] = max_decision_steps
    if rounds is not None:
        publisher.data['config']['runner_round_limit'] = rounds
    observations = Observations(publisher)
    if metric_error:
        observations.degraded('Could not read Lab metric declarations: ' + metric_error)
    publisher._publish_deferred = True
    assembly = getattr(app, 'assembly', None)
    with activate(observations, inbox=Path(config.data_dir) / 'log-inbox', background=True):
        sampler = GpuSampler(publisher, observations.lock, os.environ, getattr(config, 'resources', None))
        sampler.start()
        if assembly is not None:
            assembly.monitor_publishing = True  # nested runs started now publish their own snapshots
        try:
            return _run(app, publisher, observations, rounds, max_decision_steps, probe_paths)
        finally:
            if assembly is not None:
                assembly.monitor_publishing = False
            sampler.stop()


def _run(app, publisher, observations, rounds, max_decision_steps, probe_paths):
    def load_probes():
        from importlib.util import module_from_spec, spec_from_file_location
        for index, path in enumerate(probe_paths):
            prior = dict(observations.probes)
            try:
                spec = spec_from_file_location(f'rsicomposer_probe_{index}', Path(path).resolve())
                if spec is None or spec.loader is None:
                    raise ValueError('Expected a Python probe module')
                module = module_from_spec(spec)
                spec.loader.exec_module(module)
                module.register(observations)
            except (Exception, SystemExit) as error:
                observations.probes = prior
                observations.degraded('Could not load probe: ' + type(error).__name__)

    observations.dispatch(publisher.publish, 'running')
    observations.dispatch(load_probes)
    observations.dispatch(observations.trigger, 'start', {'run_id': app.config.run_id})
    try:
        result = app.run(rounds=rounds, max_decision_steps=max_decision_steps, wait_for_jobs=True)
        observations.dispatch(observations.trigger, 'finish', {'status': result.status})
    except BaseException as error:
        observations.finish(publisher.fail, type(error).__name__)
        raise
    observations.finish(publisher.publish, result.status)
    return result
