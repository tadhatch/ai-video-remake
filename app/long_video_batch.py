"""Approve and execute a bounded sequence of existing long-video windows."""
import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import sys
import time
import uuid

import httpx

from .long_video import fingerprint
from .long_video_execution import Execution, read
from .long_video_live import LiveExecution
from .native_video import write

READY = {'planned', 'completed', 'skipped'}


def ledger(execution):
    return {'approval': execution.approval(), 'windows': execution.status()['windows']}


def propose(execution, windows=None, limit=3):
    if limit < 1:
        raise ValueError('Batch limit must be positive')
    snapshot = ledger(execution)
    states = snapshot['windows']
    blocked = {name: item['status'] for name, item in states.items() if item['status'] not in READY}
    if blocked:
        raise ValueError(f'Existing window requires explicit recovery: {blocked}')
    pending = [name for name, item in states.items() if item['status'] == 'planned']
    order = pending[:limit] if windows is None else list(windows)
    if not order or len(order) > limit or order != pending[:len(order)]:
        raise ValueError('Approve a nonempty prefix of planned windows in plan order within the batch limit')
    proposal = {'plan_hash': execution.plan_hash, 'mode': execution.mode, 'limit': limit,
                'ledger_sha256': fingerprint(snapshot), 'windows': [
        {'id': name, 'slots': len(execution.windows[name]['model_slots']),
         'padding': execution.windows[name]['padding_frames']} for name in order],
        'prior_batches': sorted(path.stem for path in (execution.root / 'batches').glob('*.json')),
        'completed': [name for name, item in states.items() if item['status'] == 'completed'],
        'skipped': [name for name, item in states.items() if item['status'] == 'skipped']}
    return {**proposal, 'approval_token': fingerprint(proposal)}


@contextmanager
def batch_directory(execution):
    root = execution.root / 'batches'
    if root.is_symlink():
        raise ValueError('Batch receipts must stay inside the execution directory')
    root.mkdir(exist_ok=True)
    lock_path = root / '.lock'
    if lock_path.is_symlink():
        raise ValueError('Batch lock must be local')
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('Another batch is active') from error
        yield root


def native_measurements(attempt):
    if not attempt or not attempt.get('native_job'):
        return {}
    folder = Path(attempt['native_job'])
    receipt, summary = folder / 'job.json', folder / 'resource-summary.json'
    return {'backend_seconds': read(receipt).get('execution_seconds') if receipt.is_file() else None,
            'resources': read(summary) if summary.is_file() else None}


def progress(execution, record):
    states = execution.status()['windows']
    order = [window['id'] for window in record['proposal']['windows']]
    windows = {}
    measured = {}
    for name in order:
        entry = states[name]
        attempt = entry['attempts'][-1] if entry['attempts'] else None
        completed_id = record.get('completed_attempts', {}).get(name)
        snapshots = record.get('completed_measurements', {})
        telemetry = snapshots[name] if name in snapshots else native_measurements(attempt)
        windows[name] = {'state': entry['status'], 'attempt': attempt['attempt_number'] if attempt else None,
                         'prompt_id': attempt.get('prompt_id') if attempt else None,
                         'error': attempt.get('error') if attempt else None, **telemetry}
        if (completed_id and attempt['attempt_id'] == completed_id
                and telemetry.get('backend_seconds') is not None):
            slots = len(execution.windows[name]['model_slots'])
            measured.setdefault(slots, []).append(telemetry['backend_seconds'])
    remaining = [name for name in order if states[name]['status'] == 'planned']
    lengths = [len(execution.windows[name]['model_slots']) for name in remaining]
    estimate = sum(sum(measured[n]) / len(measured[n]) for n in lengths) if all(n in measured for n in lengths) else None
    summaries = [row['resources'] for row in windows.values() if row.get('resources')]

    def resource(group, key, operation):
        values = [item[group][key] for item in summaries if item[group].get(key) is not None]
        return operation(values) if values else None

    return {**record, 'windows': windows, 'sampled_batch_resources': {
                'peak_temperature_c': resource('sampled_peaks', 'temperature_c', max),
                'peak_vram_bytes': resource('sampled_peaks', 'gpu_used_bytes', max),
                'peak_container_bytes': resource('sampled_peaks', 'container_memory_bytes', max),
                'minimum_windows_ram_bytes': resource('minimum_available', 'host.available_bytes', min),
                'minimum_wsl_ram_bytes': resource('minimum_available', 'wsl_available_bytes', min),
                'minimum_windows_disk_bytes': resource('minimum_available', 'host.disk_free_bytes', min),
                'minimum_wsl_disk_bytes': resource('minimum_available', 'disk_free_bytes', min),
                'max_per_window_wsl_swap_growth_bytes': resource(
                    'paging_growth_from_first_available_sample', 'wsl_swap_bytes', max),
                'max_per_window_windows_pagefile_growth_bytes': resource(
                    'paging_growth_from_first_available_sample', 'host.pagefile_used_bytes', max),
            },
            'completed_windows': [name for name in order if states[name]['status'] == 'completed'],
            'remaining_windows': remaining, 'skipped_windows': record['proposal']['skipped'],
            'measured_backend_seconds': sum(sum(values) for values in measured.values()) if measured else None,
            'estimated_remaining_backend_seconds': estimate,
            'estimate_basis': 'Mean measured batch time for identical slot counts; excludes overhead' if estimate is not None else None}


def execute_batch(execution, windows, limit, approval, *, approve_live=False, faults=None, emit=None):
    live = execution.mode == 'live-cuda'
    if live and (not approve_live or faults is not None):
        raise ValueError('Live batch requires explicit approval and the native transport')
    initial = propose(execution, windows, limit)
    if initial['approval_token'] != approval:
        raise ValueError('Preview the current order and explicitly approve its token')
    with batch_directory(execution) as root, execution.submission_session(approve_live=approve_live):
        current = propose(execution, windows, limit)
        if current != initial:
            raise ValueError('Window state changed during approval')
        expected = ledger(execution)
        if fingerprint(expected) != current['ledger_sha256']:
            raise ValueError('Execution ledger changed during approval')
        batch_id = uuid.uuid4().hex
        path = root / f'{batch_id}.json'
        record = {'batch_id': batch_id, 'proposal': initial, 'state': 'running', 'current_window': None,
                  'elapsed_seconds': 0.0, 'reason': None, 'completed_attempts': {}, 'completed_measurements': {}}
        started = time.monotonic()

        def publish():
            record['elapsed_seconds'] = round(time.monotonic() - started, 3)
            write(path, record)
            if emit:
                emit({'batch_id': batch_id, 'receipt': str(path), **progress(execution, record)})

        try:
            for window in initial['windows']:
                name = window['id']
                if ledger(execution) != expected:
                    raise ValueError('Execution ledger changed outside the active batch')
                record['current_window'] = name
                publish()
                if ledger(execution) != expected:
                    raise ValueError('Execution ledger changed before window submission')
                results = execution._advance_locked(name, require_planned=True, fault=(faults or {}).get(name))
                if (len(results) != 1 or results[0].get('window') != name
                        or results[0]['status'] != 'completed'):
                    state = results[0]['status'] if results else 'unknown'
                    attempt = execution.status()['windows'][name]['attempts']
                    reason = attempt[-1].get('error') if attempt else None
                    raise ValueError(f'{name} stopped in state {state}' + (f': {reason}' if reason else ''))
                expected['windows'][name] = {'status': 'completed', 'attempts': results}
                if ledger(execution) != expected:
                    raise ValueError('Execution ledger changed outside the completed batch window')
                record['completed_attempts'][name] = results[0]['attempt_id']
                record['completed_measurements'][name] = native_measurements(results[0])
                publish()
            record.update(state='completed', current_window=None)
        except KeyboardInterrupt:
            record.update(state='interrupted', reason='Operator interruption. Review the window ledger.')
            publish()
            raise
        except Exception as error:
            # Persist the stop even if artifact corruption also prevents progress inspection.
            record.update(state='stopped', reason=str(error), elapsed_seconds=round(time.monotonic() - started, 3))
            write(path, record)
            raise
        publish()
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--models', type=Path)
    parser.add_argument('plan', type=Path)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('preview', 'run'):
        command = commands.add_parser(name)
        command.add_argument('--windows', nargs='+')
        command.add_argument('--limit', type=int, default=3)
        if name == 'run':
            command.add_argument('--approve', required=True)
            command.add_argument('--approve-live', action='store_true')
    inspect = commands.add_parser('status')
    inspect.add_argument('batch_id', type=lambda value: uuid.UUID(value).hex)
    args = parser.parse_args()
    ex = LiveExecution(args.plan, models=args.models) if args.live else Execution(args.plan)
    try:
        if args.action == 'preview':
            print(json.dumps(propose(ex, args.windows, args.limit), indent=2))
        elif args.action == 'status':
            path = ex.root / 'batches' / f'{args.batch_id}.json'
            record = read(path)
            if record['proposal']['plan_hash'] != ex.plan_hash or record['proposal']['mode'] != ex.mode:
                raise ValueError('Batch receipt belongs to a different plan or execution mode')
            if record['state'] == 'running':
                with (path.parent / '.lock').open('r') as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    except BlockingIOError:
                        pass
                    else:
                        record.update(state='review-required',
                                      reason='Batch process is no longer active. Inspect the window ledger.')
            print(json.dumps(progress(ex, record), indent=2))
        else:
            path = execute_batch(ex, args.windows, args.limit, args.approve, approve_live=args.approve_live,
                                 emit=lambda info: print(json.dumps(info), file=sys.stderr, flush=True))
            print(path)
    except (ValueError, RuntimeError, OSError, KeyError, httpx.HTTPError) as error:
        parser.exit(2, f'Long-video batch: {error}\n')


if __name__ == '__main__':
    main()
