"""Utilisation and memory of a monitored run's own GPUs, read from nvidia-smi on the host.

Only the devices the run may use are reported, never every GPU of a shared machine:
CUDA_VISIBLE_DEVICES of the host process when it is set, otherwise the local resource
pools of the run config. Sampling never blocks or fails the run; the first problem
(missing binary, failure, timeout, unreadable output) stops it with one warning.
"""
from math import isfinite
import shutil
import subprocess
import threading
from time import monotonic

QUERY = ('index', 'uuid', 'name', 'utilization.gpu', 'memory.used', 'memory.total', 'power.draw')
COMMAND = ('nvidia-smi', '--query-gpu=' + ','.join(QUERY), '--format=csv,noheader,nounits')
INTERVAL_SECONDS = 30
MIN_INTERVAL_SECONDS = 5
INTERVAL_ENV = 'RSICOMPOSER_MONITOR_GPU_INTERVAL'
TIMEOUT_SECONDS = 5
UNREPORTED = {'[N/A]', '[Not Supported]', 'N/A', '[Unknown Error]'}


def sampling_interval(environ):
    """Seconds between samples (0 disables) and a problem to report, if the override is unreadable."""
    raw = environ.get(INTERVAL_ENV)
    if raw is None or not raw.strip():
        return INTERVAL_SECONDS, None
    try:
        value = int(raw.strip())
    except ValueError:
        return INTERVAL_SECONDS, (f'Ignored {INTERVAL_ENV}={raw[:40]!r}: expected whole seconds; '
                                  f'sampling GPUs every {INTERVAL_SECONDS} s')
    return (max(value, MIN_INTERVAL_SECONDS) if value > 0 else 0), None


def selection(environ, resources):
    """Which GPUs belong to this run: (source, selectors), or None when the run declares none.

    Selectors are nvidia-smi indices (lanes export CUDA_DEVICE_ORDER=PCI_BUS_ID) or GPU-/MIG- UUIDs.
    """
    visible = environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        selectors = []
        for entry in (part.strip() for part in visible.split(',')):
            if entry.isascii() and entry.isdecimal():
                selectors.append(int(entry))
            elif entry.startswith(('GPU-', 'MIG-')) and len(entry) > 4:
                selectors.append(entry)
            else:
                break  # CUDA ignores an invalid entry such as -1 and every entry after it.
        return ('CUDA_VISIBLE_DEVICES', tuple(dict.fromkeys(selectors))) if selectors else None
    if not isinstance(resources, dict) or resources.get('executor', 'local') != 'local':
        return None
    pools = resources.get('pools')
    indices = set()
    for pool in pools.values() if isinstance(pools, dict) else ():
        if not isinstance(pool, dict):
            continue
        count = pool.get('gpus_per_node')
        gpus = pool.get('gpus', list(range(count)) if type(count) is int and count > 0 else [])
        if isinstance(gpus, list):
            indices.update(index for index in gpus if type(index) is int and index >= 0)
    return ('resources', tuple(sorted(indices))) if indices else None


def parse(text):
    """Rows of `nvidia-smi --query-gpu=<QUERY> --format=csv,noheader,nounits`; ValueError when unreadable."""
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split(',')]
        if len(fields) != len(QUERY):
            raise ValueError('Unexpected nvidia-smi column count')
        index, uuid, name, utilization, used, total, power = fields
        index, used, total, utilization = int(index), int(used), int(total), float(utilization)
        power = None if power in UNREPORTED else float(power)
        if (index < 0 or not name or not 0 <= utilization <= 100 or used < 0 or total < 0
                or power is not None and not (isfinite(power) and power >= 0)):
            raise ValueError('Out-of-range nvidia-smi value')
        rows.append({'index': index, 'uuid': uuid, 'name': name[:100],
                     'utilization_percent': int(utilization) if utilization.is_integer() else utilization,
                     'memory_used_mib': used, 'memory_total_mib': total, 'power_w': power})
    return rows


def select(rows, selectors):
    """The reported rows of the selected GPUs, in selector order; unmatched selectors are skipped.

    A UUID matches the uuid column exactly or as a unique prefix, as CUDA accepts. MIG instances
    do not appear in that column, so a MIG- selector matches nothing.
    """
    chosen = {}
    for selector in selectors:
        if type(selector) is int:
            match = [row for row in rows if row['index'] == selector]
        else:
            match = ([row for row in rows if row['uuid'] == selector]
                     or [row for row in rows if row['uuid'].startswith(selector)])
        if len(match) == 1:
            chosen.setdefault(match[0]['index'], match[0])
    return list(chosen.values())


class Unavailable(Exception):
    """GPU telemetry cannot be read on this host; the message says why."""


def read(selectors):
    """One nvidia-smi reading of the selected GPUs; raises Unavailable."""
    if shutil.which(COMMAND[0]) is None:
        raise Unavailable('nvidia-smi was not found on PATH')
    try:
        result = subprocess.run(COMMAND, capture_output=True, text=True, timeout=TIMEOUT_SECONDS, check=False)
    except subprocess.TimeoutExpired:
        raise Unavailable(f'nvidia-smi did not answer within {TIMEOUT_SECONDS} s') from None
    except OSError as error:
        raise Unavailable('nvidia-smi could not be started: ' + type(error).__name__) from None
    if result.returncode:
        raise Unavailable(f'nvidia-smi exited with status {result.returncode}')
    try:
        gpus = select(parse(result.stdout), selectors)
    except ValueError:
        raise Unavailable('could not read the nvidia-smi output') from None
    if not gpus:
        raise Unavailable('nvidia-smi reported none of the selected GPUs')
    return gpus


class GpuSampler:
    """Daemon thread that adds one sample per selected GPU to the run snapshot every interval."""
    def __init__(self, publisher, lock, environ, resources):
        self.publisher, self.lock = publisher, lock
        self.environ, self.resources = environ, resources
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self.interval, problem = sampling_interval(self.environ)
        if problem:
            self._warn(problem)
        chosen = selection(self.environ, self.resources) if self.interval else None
        if chosen is None:
            return
        self.source, self.selectors = chosen
        self._thread = threading.Thread(target=self._sample, name='rsi-gpu-telemetry', daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            # A reading still in flight is discarded; the run does not wait for it.
            self._thread.join(timeout=1)

    def _sample(self):
        tick = monotonic()
        while not self._stop.is_set():
            try:
                gpus = read(self.selectors)
                with self.lock:
                    if self._stop.is_set():
                        return
                    self.publisher.observe_gpus(self.interval, self.source, gpus)
            except Unavailable as error:
                return self._warn('GPU telemetry stopped: ' + str(error))
            except Exception as error:  # Never let telemetry fail the run.
                return self._warn('GPU telemetry stopped: ' + type(error).__name__)
            tick = max(tick + self.interval, monotonic())  # No burst of catch-up samples.
            self._stop.wait(max(0, tick - monotonic()))

    def _warn(self, message):
        with self.lock:
            if not self._stop.is_set() or self._thread is None:
                self.publisher.log(message, source='observation', level='WARNING')
                self.publisher.publish()
