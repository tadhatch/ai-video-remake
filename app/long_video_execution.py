"""Sequential, simulator-only execution of an immutable native window plan."""
import fcntl
import json
import shutil
import time
import uuid
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from PIL import Image

from . import native_restore, native_video, video_assembly
from .comfy_video import graph
from .inpaint import validate_output
from .jobs import now
from .long_video_cli import read_plan, validate
from .masks import read_source, validate_mask
from .video_manifest import Manifest
from .video_media import digest

UNRESOLVED = {'preparing', 'submitting', 'queued', 'running', 'uncertain', 'reconciliation-required'}
FAULTS = ('preflight', 'busy', 'failed', 'interrupt', 'uncertain', 'missing-history', 'corrupt', 'count', 'order')


def read(path):
    return json.loads(path.read_text())


def end_attempt(state, status, error=None):
    finished = now()
    elapsed = (datetime.fromisoformat(finished) - datetime.fromisoformat(state['created_at'])).total_seconds()
    state.update(status=status, error=error, finished_at=finished, elapsed_seconds=max(0, elapsed))


@contextmanager
def decode_workspace(folder):
    with TemporaryDirectory(dir=folder, prefix='.decoded-') as temporary:
        work = Path(temporary)
        try:
            yield work
        except (OSError, ValueError, RuntimeError):
            decoded = work / 'decoded'
            if decoded.exists() and not (folder / 'rejected-decoded').exists():
                decoded.rename(folder / 'rejected-decoded')
            raise


class SimulatedBackend:
    """Persistent local stand-in for submission, queue and history. No network transport."""

    def __init__(self, root, attempt, window, fault=None):
        self.root, self.attempt, self.window, self.fault = root, attempt, window, fault

    def require_idle(self):
        if self.fault == 'preflight':
            raise ValueError('Simulated resource telemetry unavailable')
        if self.fault == 'busy':
            raise ValueError('Simulated backend queue is active')
        return {'mode': 'simulation', 'queue_running': [], 'queue_pending': [],
                'free_bytes': shutil.disk_usage(self.root).free, 'collected_at': now()}

    def submit(self, workflow, client_id=None):
        prompt = str(uuid.uuid4())
        receipt = {'prompt_id': prompt, 'client_id': client_id, 'status': 'failed' if self.fault == 'failed'
                   else 'completed', 'fault': self.fault, 'workflow_sha256': digest(self.attempt / 'workflow.json')}
        audit = self.root / 'submissions'
        audit.mkdir(exist_ok=True)
        native_video.write(audit / f'{prompt}.json', receipt)
        if self.fault != 'missing-history':
            native_video.write(self.root / f'{prompt}.json', receipt)
        if self.fault == 'uncertain':
            raise httpx.ReadError('Simulated disconnect after backend accepted the prompt')
        return prompt

    def history(self, prompt):
        if not prompt:
            return None
        candidate = self.root / f'{uuid.UUID(prompt)}.json'
        return read(candidate) if candidate.is_file() else None

    def terminal_failure(self, prompt):
        self.require_idle()
        receipt = self.history(prompt)
        if receipt is None or receipt['status'] != 'failed' or receipt['prompt_id'] != prompt:
            raise ValueError('Simulated history did not confirm a terminal unsuccessful prompt')
        return receipt

    def decode(self, history, destination, dimensions):
        slots = list(range(len(self.window['model_slots'])))
        if history['fault'] == 'count':
            slots.pop()
        if history['fault'] == 'order':
            slots[:2] = reversed(slots[:2])
        color = int(self.window['id'][1:])
        result = []
        for index in slots:
            path = destination / f'{index:03d}.png'
            if history['fault'] == 'corrupt' and index == 0:
                path.write_bytes(b'simulated corrupt PNG')
            else:
                Image.new('RGB', dimensions, ((70 * color + index) % 256, 40, 211)).save(path)
            result.append((index, path))
        return result


class Execution:
    mode = 'simulation'
    assembly_prefix = '7b1'

    def __init__(self, path, config=None):
        self.path = Path(path).absolute()
        self.stored = read_plan(self.path)
        self.plan = self.stored['plan']
        self.plan_hash = self.stored['plan_hash']
        self.root = self.path.parent / self.mode
        self.video = self.path.parent.parent.parent
        self.config = config
        self.windows = {window['id']: window for window in self.plan['windows']}

    def preflight(self):
        validate(self.path, self.stored, self.config)
        if self.plan['status'] != 'planned':
            raise ValueError('Resolve blocked frame and mask records before execution')
        if not self.plan['timelines']['model_cadence_matches_source']:
            raise ValueError('Execution requires exact CFR source/model cadence and final hold')
        layout = self.plan['source'].get('extraction_layout')
        if not layout or (layout['bit_depth'], layout['channels']) != (8, 3):
            raise ValueError('Execution currently requires 8-bit RGB extraction')
        estimate = self.plan['workload']
        needed = estimate['temporary_model_pixel_payload_bytes'] + 2 * estimate['final_source_pixel_payload_bytes']
        if shutil.disk_usage(self.video).free < needed:
            raise ValueError('Insufficient free space for the simulated execution payload')

    def approval(self):
        if self.root.is_symlink():
            raise ValueError('Execution state directory must be local')
        path = self.root / 'approval.json'
        if path.is_file():
            value = read(path)
            if (value.get('schema') == 1 and value.get('plan_hash') == self.plan_hash
                    and value.get('mode') == self.mode):
                self.check_references(value.get('references', {}))
                return value
        raise ValueError('Initialize this plan with init --approve before execution')

    def check_references(self, references):
        for wid, index in references.items():
            window = self.windows.get(wid)
            if (window is None or window['initial_state'] != 'planned'
                    or not any(ref['source_index'] == index and ref['explicit'] for ref in window['references'])):
                raise ValueError('Conditioning requires an explicit source reference candidate in this window scene')

    def initialize(self, references=None):
        self.preflight()
        references = references or {}
        self.check_references(references)
        if self.root.is_symlink():
            raise ValueError('Execution state directory must be local')
        self.root.mkdir(exist_ok=True)
        with self.lock():
            approval = self.root / 'approval.json'
            if not approval.exists():
                (self.root / 'backend').mkdir(exist_ok=True)
                native_video.write(approval, {'schema': 1, 'plan_hash': self.plan_hash, 'mode': self.mode,
                                              'references': references})
            saved = self.approval()
            if saved.get('references', {}) != references:
                raise ValueError('An existing approval has different reference selections')
            return saved

    @contextmanager
    def lock(self):
        if self.root.is_symlink():
            raise ValueError('Execution state directory must be local')
        with (self.root / 'lock').open('a') as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError('Another command owns the execution lock') from error
            yield

    def attempts(self, window):
        if window not in self.windows:
            raise ValueError(f'Unknown window {window}')
        folder = self.root / window
        result = []
        for path in sorted(folder.glob('*/job.json')):
            state = read(path)
            number = len(result) + 1
            if (state['plan_hash'] != self.plan_hash or state['window'] != window
                    or state['attempt_number'] != number
                    or path.parent.name != f'{number:06d}-{state["attempt_id"]}'):
                raise ValueError(f'Attempt receipt identity changed for {window}')
            result.append((path.parent, state))
        # An orphan directory may have been created just before a client interruption.
        if folder.is_dir() and len(list(folder.iterdir())) != len(result):
            raise ValueError(f'Incomplete attempt receipt for {window}. Inspect the execution ledger.')
        return result

    def status(self):
        self.approval()
        result = {}
        for wid, window in self.windows.items():
            history = [state for _, state in self.attempts(wid)]
            result[wid] = {'status': history[-1]['status'] if history else window['initial_state'],
                           'attempts': history}
        return {'mode': self.mode, 'plan_hash': self.plan_hash, 'windows': result}

    def stage(self, folder, window):
        dimensions = self.plan['configuration']['dimensions']
        for name in ('source', 'model-source', 'authoritative-masks', 'conditioning-masks'):
            (folder / name).mkdir()
        mapping = []
        for slot in window['model_slots']:
            frame = self.plan['frames'][slot['source_index']]
            index = slot['processing_index']
            name = f'{index:03d}.png'
            original = self.video / frame['frame_path']
            mask_path = self.video / frame['mask_path']
            data, mask_data = original.read_bytes(), mask_path.read_bytes()
            if (sha256(data).hexdigest() != frame['frame_sha256']
                    or sha256(mask_data).hexdigest() != frame['mask_sha256']):
                raise ValueError('A staged source or mask differs from the approved plan')
            picture = read_source(data)
            mask = validate_mask(BytesIO(mask_data), picture.size)
            box = native_restore.canvas_box(picture.size, dimensions)
            (folder / 'source' / name).write_bytes(data)
            # Original mask bytes remain provenance even for a repeated padding image.
            (folder / 'authoritative-masks' / name).write_bytes(mask_data)
            conditioning = Image.new('L', picture.size) if slot['synthetic'] else mask
            native_restore.condition(picture, dimensions, box).save(folder / 'model-source' / name)
            native_restore.condition(conditioning, dimensions, box, mask=True).save(folder / 'conditioning-masks' / name)
            mapping.append({**slot, 'source_sha256': frame['frame_sha256'],
                            'mask_sha256': frame['mask_sha256'], 'canvas_box': list(box)})
        native_video.write(folder / 'mapping.json', mapping)
        settings = self.plan['configuration']
        inputs = [f'model-source/{index:03d}.png' for index in range(len(mapping))]
        masks = [f'conditioning-masks/{index:03d}.png' for index in range(len(mapping))]
        reference_index = self.approval().get('references', {}).get(window['id'])
        reference = None
        if reference_index is not None:
            record = self.plan['frames'][reference_index]
            data = (self.video / record['frame_path']).read_bytes()
            if sha256(data).hexdigest() != record['frame_sha256']:
                raise ValueError('Approved reference source hash changed')
            picture = read_source(data)
            reference = 'reference.png'
            box = native_restore.canvas_box(picture.size, dimensions)
            native_restore.condition(picture, dimensions, box).save(folder / reference)
        workflow = graph(settings['components'], inputs, *dimensions, settings['seed'],
                         settings['prompt'], settings['steps'], masks, reference=reference)
        native_video.write(folder / 'workflow.json', workflow)
        return workflow

    @staticmethod
    def staged_hashes(folder):
        hashes = native_video.staged_hashes(folder)
        if (folder / 'reference.png').is_file():
            hashes['reference.png'] = digest(folder / 'reference.png')
        return hashes

    def verify_staged(self, folder, state):
        if (self.staged_hashes(folder) != state['staged_input_hashes']
                or digest(folder / 'mapping.json') != state['mapping_sha256']
                or digest(folder / 'workflow.json') != state['workflow_sha256']):
            raise ValueError('Staged input, mapping or workflow hash changed')

    def finish(self, folder, state, backend):
        persist = lambda: native_video.write(folder / 'job.json', state)
        start = time.monotonic()
        history = backend.history(state['prompt_id'])
        if history is None:
            state.update(status='uncertain', error='Backend history missing for the known prompt')
            persist()
            return state
        if (history['prompt_id'] != state['prompt_id'] or history['client_id'] != state['attempt_id']
                or history['workflow_sha256'] != state['workflow_sha256']):
            state.update(status='uncertain', error='Backend receipt does not match submission identity')
            persist()
            return state
        native_video.write(folder / 'history.json', history)
        state['backend_history_sha256'] = digest(folder / 'history.json')
        if history['status'] == 'failed':
            end_attempt(state, 'failed', 'Simulated terminal execution failure')
        elif history['status'] == 'completed':
            try:
                self.verify_staged(folder, state)
                window = self.windows[state['window']]
                mapping = read(folder / 'mapping.json')
                dimensions = self.plan['configuration']['dimensions']
                if (folder / 'outputs').exists():
                    receipt = read(folder / 'outputs' / 'validation.json')
                    self.verify_outputs(folder, {**state, 'validation': receipt})
                    state['validation'] = receipt
                    end_attempt(state, 'completed')
                    persist()
                    return state
                with decode_workspace(folder) as staged:
                    decoded = staged / 'decoded'
                    decoded.mkdir()
                    ordered = backend.decode(history, decoded, dimensions)
                    paths = [path for _, path in ordered]
                    native_video.validate_frames(paths, tuple(dimensions), len(mapping))
                    if [i for i, _ in ordered] != list(range(len(mapping))):
                        raise ValueError('Decoded output order differs from model slots')
                    candidates = staged / 'candidates'
                    candidates.mkdir()
                    outputs = {}
                    for entry, path in zip(mapping, paths):
                        with Image.open(path) as image:
                            if image.mode != 'RGB':
                                raise ValueError('Expected RGB model output')
                            if entry['synthetic']:
                                continue
                            filename = path.name
                            data = (folder / 'source' / filename).read_bytes()
                            source = read_source(data)
                            mask = validate_mask(folder / 'authoritative-masks' / filename, source.size)
                            candidate = candidates / filename
                            if mask.getbbox():
                                native_restore.composite(source, mask, image, tuple(entry['canvas_box'])).save(candidate)
                            else:
                                candidate.write_bytes(data)
                            outputs[str(entry['source_index'])] = {
                                'slot': entry['processing_index'], 'sha256': digest(candidate),
                                'authoritative_mask_sha256': entry['mask_sha256'],
                                'candidate': f'outputs/candidates/{filename}',
                                'clean_byte_identical': not bool(mask.getbbox()), 'outside_mask_exact': True}
                    decoded_hashes = {path.name: digest(path) for path in paths}
                    publish = staged / 'publish'
                    publish.mkdir()
                    candidates.rename(publish / 'candidates')
                    decoded.rename(publish / 'decoded')
                    receipt = {'model_slots': len(mapping), 'padding_excluded': window['padding_frames'],
                               'decoded_hashes': decoded_hashes, 'outputs': outputs}
                    native_video.write(publish / 'validation.json', receipt)
                    publish.rename(folder / 'outputs')
                self.verify_outputs(folder, {**state, 'validation': receipt})
                state['validation'] = receipt
                end_attempt(state, 'completed')
            except (OSError, ValueError, RuntimeError) as error:
                end_attempt(state, 'corrupt', str(error))
        else:
            state.update(status='uncertain', error='Unsupported simulated backend state')
        state['validation_seconds'] = time.monotonic() - start
        persist()
        return state

    def recover(self, window, folder, state):
        if not state.get('prompt_id') or not state.get('submission_attempted'):
            if state['status'] == 'preparing' and state.get('submission_attempted') is False:
                end_attempt(state, 'blocked', 'Client stopped before submission')
            else:
                state.update(status='uncertain', error='No verified backend prompt identity')
            native_video.write(folder / 'job.json', state)
            return state
        backend = SimulatedBackend(self.root / 'backend', folder, self.windows[window])
        return self.finish(folder, state, backend)

    def start(self, window_id, fault=None, retry=False):
        window = self.windows[window_id]
        attempts = self.attempts(window_id)
        if window['initial_state'] == 'skipped':
            if retry:
                raise ValueError('Skipped windows do not have retryable work')
            return {'window': window_id, 'status': 'skipped'}
        if attempts:
            previous_folder, previous = attempts[-1]
            if previous['status'] == 'completed' and not retry:
                self.verify_window(window_id)
                return previous
            if not retry:
                raise ValueError('Existing attempt requires resume or explicit retry')
            previous_backend = SimulatedBackend(self.root / 'backend', previous_folder, window)
            if (previous['status'] == 'blocked' and previous.get('submission_attempted') is False
                    and not previous.get('prompt_id') and not (previous_folder / 'outputs').exists()):
                evidence = {'pre_submission': True}
            elif (previous['status'] == 'failed' and previous.get('prompt_id')
                  and previous.get('submission_attempted') is True and not (previous_folder / 'outputs').exists()):
                evidence = previous_backend.terminal_failure(previous['prompt_id'])
                if (evidence['client_id'] != previous['attempt_id']
                        or evidence['workflow_sha256'] != previous['workflow_sha256']):
                    raise ValueError('Terminal failure evidence does not match the previous attempt')
            else:
                raise ValueError('Retry requires verified pre-submission blocking or terminal failure')
            # A replacement attempt must not be allocated until preflight passes.
            SimulatedBackend(self.root / 'backend', previous_folder, window, fault).require_idle()
        elif retry:
            raise ValueError('No previous attempt to retry')
        else:
            evidence = None
        folder, state = self.allocate(window_id, attempts, evidence)
        attempt_id = state['attempt_id']
        backend = SimulatedBackend(self.root / 'backend', folder, window, fault)
        persist = lambda: native_video.write(folder / 'job.json', state)
        try:
            state['resource_preflight'] = backend.require_idle()
            workflow = self.stage(folder, window)
            state.update(staged_input_hashes=self.staged_hashes(folder),
                         workflow_sha256=digest(folder / 'workflow.json'), mapping_sha256=digest(folder / 'mapping.json'))
            self.verify_staged(folder, state)
            backend.require_idle()
        except (OSError, ValueError, RuntimeError) as error:
            end_attempt(state, 'blocked', str(error))
            persist()
            return state
        ids = [item['prompt_id'] for _, item in attempts if item.get('prompt_id')]
        try:
            native_video.submit_once(backend, workflow, state, persist, attempt_id, ids)
        except (RuntimeError, httpx.HTTPError):
            return state
        if fault == 'interrupt':
            return state
        return self.finish(folder, state, backend)

    def allocate(self, window_id, attempts, evidence):
        attempt_id = uuid.uuid4().hex
        number = len(attempts) + 1
        folder = self.root / window_id / f'{number:06d}-{attempt_id}'
        folder.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=folder.parent, prefix='.attempt-') as temporary:
            ready = Path(temporary) / 'receipt'
            ready.mkdir()
            state = {'schema': 1, 'mode': self.mode, 'plan_hash': self.plan_hash, 'window': window_id,
                     'attempt_id': attempt_id, 'attempt_number': number, 'status': 'preparing', 'prompt_id': None,
                     'configuration': self.plan['configuration'],
                     'source_sha256': self.plan['source']['sha256'], 'created_at': now(), 'retry_evidence': evidence,
                     'reference_source_index': self.approval().get('references', {}).get(window_id)}
            if self.mode == 'simulation':
                state['submission_attempted'] = False
            native_video.write(ready / 'job.json', state)
            ready.rename(folder)
        return folder, state

    @contextmanager
    def submission_session(self, *, approve_live=False):
        self.approval()
        with self.lock(), Manifest.open(self.video, readonly=True) as manifest, manifest.writer():
            yield

    def advance(self, window=None, *, limit=1, fault=None, retry=False, resume=False, require_planned=False,
                approve_live=False):
        with self.submission_session(approve_live=approve_live):
            return self._advance_locked(window, limit=limit, fault=fault, retry=retry, resume=resume,
                                        require_planned=require_planned)

    def _advance_locked(self, window=None, *, limit=1, fault=None, retry=False, resume=False, require_planned=False):
        if limit < 1 or (window and limit != 1):
            raise ValueError('Use a positive limit and at most one attempt for a specific window')
        self.preflight()
        states = self.status()['windows']
        unresolved = [(wid, *self.attempts(wid)[-1]) for wid, entry in states.items()
                      if entry['status'] in UNRESOLVED]
        if unresolved:
            if not resume or len(unresolved) != 1:
                raise ValueError('An unresolved attempt blocks new submissions. Use resume to reconcile it.')
            return [self.recover(*unresolved[0])]
        if resume:
            return []
        for wid, entry in states.items():
            if entry['status'] == 'completed':
                self.verify_window(wid)
        failures = [wid for wid, entry in states.items()
                    if entry['status'] in ('blocked', 'failed', 'corrupt')]
        if failures and (not retry or failures != [window]):
            raise ValueError('A failed, blocked or corrupt attempt blocks new work. Inspect its receipt.')
        if require_planned and (window not in states or states[window]['status'] != 'planned'):
            raise ValueError('Batch window must still be planned under the execution lock')
        targets = [window] if window else [wid for wid, entry in states.items() if entry['status'] == 'planned']
        results = []
        for wid in targets[:limit]:
            result = self.start(wid, fault, retry)
            results.append(result)
            if result['status'] not in ('completed', 'skipped'):
                break
        return results

    def verify_window(self, window):
        attempts = self.attempts(window)
        if not attempts or attempts[-1][1]['status'] != 'completed':
            raise ValueError(f'Window {window} has no completed attempt')
        return self.verify_outputs(*attempts[-1])

    def verify_outputs(self, folder, state):
        self.verify_staged(folder, state)
        history_path = folder / 'history.json'
        if state.get('backend_history_sha256') is not None and digest(history_path) != state['backend_history_sha256']:
            raise ValueError('Backend history receipt changed')
        history = read(history_path)
        if (history['status'] != 'completed' or history['prompt_id'] != state['prompt_id']
                or history['client_id'] != state['attempt_id'] or history['workflow_sha256'] != state['workflow_sha256']):
            raise ValueError('Backend history does not agree with the completed attempt')
        receipt = state['validation']
        if read(folder / 'outputs' / 'validation.json') != receipt:
            raise ValueError('Output validation receipt changed')
        mapping = read(folder / 'mapping.json')
        real = {str(item['source_index']): item for item in mapping if not item['synthetic']}
        if (set(receipt['outputs']) != set(real)
                or receipt['padding_excluded'] != len(mapping) - len(real)
                or receipt['model_slots'] != len(mapping)
                or len(receipt['decoded_hashes']) != len(mapping)):
            raise ValueError('Output mapping is incomplete or includes synthetic slots')
        decoded = folder / 'outputs' / 'decoded'
        if {p.name: digest(p) for p in decoded.glob('*.png')} != receipt['decoded_hashes']:
            raise ValueError('Decoded model output hash changed')
        for index, candidate in receipt['outputs'].items():
            entry = real[index]
            filename = f'{entry["processing_index"]:03d}.png'
            if (candidate['slot'] != entry['processing_index']
                    or candidate['candidate'] != f'outputs/candidates/{filename}'
                    or candidate['authoritative_mask_sha256'] != entry['mask_sha256']):
                raise ValueError('Candidate identity disagrees with approved slot mapping')
            image = folder / candidate['candidate']
            if digest(image) != candidate['sha256']:
                raise ValueError('Candidate output hash changed')
            original = (folder / 'source' / filename).read_bytes()
            source = read_source(original)
            mask = validate_mask(folder / 'authoritative-masks' / filename, source.size)
            data = image.read_bytes()
            validate_output(source, mask, read_source(data))
            if not mask.getbbox() and data != original:
                raise ValueError('Clean candidate bytes changed')
        return folder, receipt['outputs']

    def candidates(self):
        self.approval()
        self.preflight()
        result = {}
        for window in self.windows:
            history = self.attempts(window)
            if history and history[-1][1]['status'] == 'completed':
                folder, candidates = self.verify_window(window)
                result[window] = {index: {**value, 'path': str(folder / value['candidate'])}
                                  for index, value in candidates.items()}
        return result

    def final_frames(self):
        candidates = self.candidates()
        for window in self.windows.values():
            if window['initial_state'] == 'planned' and window['id'] not in candidates:
                raise ValueError(f'Window {window["id"]} must complete before final publication')
        entries = []
        for entry in self.plan['output_ownership']:
            index = entry['source_index']
            owner = entry['owner']
            original = self.plan['frames'][index]
            if owner == 'source-png':
                entries.append({**entry, 'path': str(self.video / original['frame_path']),
                                'sha256': original['frame_sha256']})
                continue
            candidate = candidates.get(owner, {}).get(str(index))
            if candidate is None:
                raise ValueError(f'Designated owner {owner} is missing for frame {index}')
            entries.append({**entry, **candidate})
        return entries

    def publish_selection(self):
        self.approval()
        with self.lock():
            path = self.root / 'selected-frames.json'
            ledger = {'schema': 1, 'mode': self.mode, 'plan_hash': self.plan_hash,
                      'frames': self.final_frames()}
            if path.is_symlink():
                raise ValueError('Selected frame inventory must be local')
            if path.exists():
                if read(path) != ledger:
                    raise ValueError('Existing selected frame inventory differs from verified ownership')
            else:
                native_video.write(path, ledger)
            return {'path': str(path), 'frame_count': len(ledger['frames']), 'sha256': digest(path)}

    def assemble(self, preview=False):
        self.approval()
        with self.lock(), Manifest.open(self.video, readonly=True) as manifest, manifest.writer():
            entries = self.final_frames()
            source = Path(self.plan['source']['source'])
            profile = 'comparison' if preview else 'master'
            settings = {'profile': profile, 'partial': True, 'audio': 'auto', 'crf': 19, 'preset': 'medium',
                        'magnify': False, 'masks': False, 'annotate': False}
            # Reuse Phase 3C stream policy, timeline, muxing and verification.
            baseline = video_assembly.build_assembly(manifest, source, settings, original_only=True)
            frames = []
            for frame, entry, approved in zip(baseline.frames, entries, self.plan['frames']):
                clean = entry['owner'] == 'source-png'
                frames.append(replace(frame, selected=Path(entry['path']), selected_sha256=entry['sha256'],
                                      state='skipped' if clean else 'repaired', substitution=None,
                                      mask=self.video / approved['mask_path'], mask_sha256=approved['mask_sha256']))
            plan = replace(baseline, frames=frames, settings={**baseline.settings, 'partial': False,
                                                              ('long_video_simulation' if self.mode == 'simulation' else
                                                               'long_video_live'): self.plan_hash})
            name = f'{self.assembly_prefix}-{self.plan_hash[:24]}-{profile}'
            return video_assembly.assemble(manifest, plan, name)
