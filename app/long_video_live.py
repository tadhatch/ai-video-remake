"""Bridge approved long-video windows to the existing CUDA native job adapter."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import gettempdir
from types import SimpleNamespace
from fractions import Fraction
import fcntl
import os
import shutil
import subprocess
import time
import uuid

import httpx
from PIL import Image

from . import native_reference, native_restore, native_video
from .comfy import BackendExecutionError
from .config import configuration_directory, load_settings
from .long_video_execution import Execution, end_attempt, read
from .masks import read_source
from .video_media import decode_frames, digest, probe_video


class NativeResult:
    """Read-only adapter for the controller's common candidate validation."""

    def __init__(self, job, state, attempt):
        self.job, self.state, self.attempt = job, state, attempt

    def history(self, prompt):
        return {'prompt_id': prompt, 'client_id': self.attempt['attempt_id'], 'status': 'completed',
                'workflow_sha256': self.attempt['workflow_sha256'],
                'native_job': str(self.job), 'native_receipt_sha256': digest(self.job / 'job.json')}

    def decode(self, history, destination, dimensions):
        paths = sorted((self.job / 'model-generated').glob('*.png'))
        if paths != [self.job / 'model-generated' / f'{i:03d}.png' for i in range(len(paths))]:
            raise ValueError('Native output filenames do not identify consecutive slots')
        return [(i, Path(shutil.copyfile(path, destination / path.name))) for i, path in enumerate(paths)]


class LiveExecution(Execution):
    mode = 'live-cuda'
    assembly_prefix = '7b2'
    endpoint = 'http://127.0.0.1:18188'
    telemetry = 'http://127.0.0.1:18189'

    def __init__(self, path, config=None, models=None):
        super().__init__(path, config)
        self.models = models.resolve() if models is not None else None
        self.project = self.video.parent.parent
        self.config = configuration_directory(config)

    def preflight(self):
        super().preflight()
        settings = self.plan['configuration']
        profile = load_settings('pc-video', config_dir=self.config)
        if (settings['machine_profile'] != 'pc-video' or settings['profile'] != {
                'runtime': 'docker-wsl2', 'device': 'cuda', 'inference_provider': 'comfyui'}
                or settings['model'] != 'wan-vace-1.3b'
                or settings['geometry'] != 'full-frame' or settings['conditioning_mask_expansion'] != 0
                or profile.comfy_url.rstrip('/') != self.endpoint):
            raise ValueError('Live long-video execution requires the dedicated pc-video Wan CUDA profile on port 18188')
        pinned = native_video.components(self.config / 'native-video.yaml')
        official = native_video.components(Path(__file__).resolve().parents[1] / 'config' / 'native-video.yaml')
        if pinned != official:
            raise ValueError('Live long-video execution requires the repository-pinned Wan components')

    @contextmanager
    def transport_lock(self):
        directory = Path(gettempdir()) / f'wan-long-video-{os.getuid()}'
        directory.mkdir(mode=0o700, exist_ok=True)
        if directory.is_symlink() or directory.stat().st_uid != os.getuid():
            raise ValueError('Invalid local CUDA transport lock directory')
        with (directory / 'comfyui-18188.lock').open('a') as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError('Another long-video job owns the CUDA transport') from error
            yield

    @contextmanager
    def submission_session(self, *, approve_live=False):
        if not approve_live:
            raise ValueError('Live work requires --approve-live for this command')
        if not self.models or not self.models.is_dir():
            raise ValueError('Set --models to the existing Wan checkpoint directory')
        with self.transport_lock(), super().submission_session():
            yield

    def advance(self, window=None, *, limit=1, fault=None, retry=False, resume=False, approve_live=False,
                require_planned=False):
        if fault or limit != 1 or (not resume and not window):
            raise ValueError('Live execution accepts one explicitly named window per command')
        return super().advance(window, limit=1, retry=retry, resume=resume, require_planned=require_planned,
                               approve_live=approve_live)

    def native_path(self, state):
        return self.project / 'native-video' / f'lv-{state["attempt_id"]}'

    def prepare_carrier(self, folder, state, window):
        started = time.monotonic()
        self.stage(folder, window)
        mapping = read(folder / 'mapping.json')
        rate = Fraction(self.plan['configuration']['fps'])
        carrier_mapping = [{'source_pts': entry['model_pts'], 'source_duration': str(1/rate)} for entry in mapping]
        carrier = folder / 'carrier.mp4'
        native_restore.render_clip(folder / 'source', carrier, carrier_mapping, 1/rate, lossless=True)
        stream = probe_video(carrier)[0]['video']
        expected = native_video.staged_hashes(folder)
        # The lossless carrier is a separate model input, with its own 0-based clock.
        # Verify its pixels and hash the exact PNG bytes the native decoder will produce.
        masks = []
        padding = folder / 'padding-mask.png'
        for index, pixels in decode_frames(carrier, stream['index'], list(range(len(mapping)))):
            filename = f'{index:03d}.png'
            source = read_source(pixels)
            if source.tobytes() != read_source((folder / 'source' / filename).read_bytes()).tobytes():
                raise ValueError('Carrier pixels differ from the approved source frame')
            expected[f'source/{filename}'] = sha256(pixels).hexdigest()
            mask = folder / 'authoritative-masks' / filename
            if mapping[index]['synthetic']:
                # Padding can have no compositing authority even if the repeated frame is damaged.
                if not padding.exists():
                    Image.new('L', source.size).save(padding)
                mask = padding
                expected[f'authoritative-masks/{filename}'] = digest(mask)
            masks.append({'index': index, 'pts': mapping[index]['model_pts'],
                          'mask': str(mask.relative_to(folder))})
        if len(masks) != len(mapping):
            raise ValueError('Native carrier is missing ordered slots')
        carrier_sha = digest(carrier)
        native_video.write(folder / 'carrier-masks.json', {'source_sha256': carrier_sha, 'frames': masks})
        binding = {'plan_hash': self.plan_hash, 'window': window['id'], 'attempt_id': state['attempt_id'],
                   'original_source_sha256': self.plan['source']['sha256'], 'carrier_sha256': carrier_sha,
                   'mapping_sha256': digest(folder / 'mapping.json'), 'staged_hashes': expected,
                   'mask_sha256': [digest(folder / entry['mask']) for entry in masks]}
        reference_index = state.get('reference_source_index')
        if reference_index is not None:
            frame = self.plan['frames'][reference_index]
            _, identity = native_reference.prepare(self.video / frame['frame_path'],
                                                   self.plan['configuration']['dimensions'])
            if identity['original_sha256'] != frame['frame_sha256']:
                raise ValueError('Approved reference source changed before staging')
            binding['reference_sha256'] = identity['processed_sha256']
        state.update(staged_input_hashes=self.staged_hashes(folder), mapping_sha256=binding['mapping_sha256'],
                     workflow_sha256=digest(folder / 'workflow.json'), native_binding=binding,
                     native_job=str(self.native_path(state)), input_staging_seconds=time.monotonic() - started)
        native_video.write(folder / 'job.json', state)

    def arguments(self, folder, state, failed_prompt=None, blocked_retry=False):
        self.verify_staged(folder, state)
        settings = self.plan['configuration']
        reference = state.get('reference_source_index')
        if reference is not None:
            frame = self.plan['frames'][reference]
            reference = self.video / frame['frame_path']
            if digest(reference) != frame['frame_sha256']:
                raise ValueError('Approved reference source changed')
        return SimpleNamespace(name=self.native_path(state).name, source=folder / 'carrier.mp4',
                               models=self.models, backend_pid=None, cuda_telemetry=self.telemetry,
                               cuda_min_available_mib=4096, cuda_max_paging_mib=2048, max_temperature_c=None,
                               comfy_revision=settings['workflow']['comfy_revision'], prompt=settings['prompt'],
                               mask_manifest=folder / 'carrier-masks.json', reference_image=reference,
                               start=0, length=len(self.windows[state['window']]['model_slots']),
                               width=settings['dimensions'][0], height=settings['dimensions'][1],
                               fps=settings['fps'], seed=settings['seed'], steps=settings['steps'], timeout=7200,
                               long_window_contract=state['native_binding'], retry_failed_prompt_id=failed_prompt,
                               retry_blocked_attempt=blocked_retry,
                               previous_prompt_ids=tuple(s['prompt_id'] for _, s in self.attempts(state['window'])
                                                         if s.get('prompt_id') and s['attempt_id'] != state['attempt_id']))

    def native_state(self, state):
        job = self.native_path(state)
        receipt = job / 'job.json'
        if not job.exists():
            return None
        if job.is_symlink() or receipt.is_symlink():
            raise ValueError('Native job receipt must remain within the project')
        if not receipt.is_file():
            if not any(job.iterdir()):
                return None
            raise ValueError('Native job has artifacts without a submission receipt')
        native = read(receipt)
        if (native['spec'].get('long_window') != state.get('native_binding')
                or native['spec']['backend'] != self.endpoint):
            raise ValueError('Native receipt does not belong to this window attempt')
        return native

    def start(self, window_id, fault=None, retry=False):
        window = self.windows.get(window_id)
        if window is None:
            raise ValueError(f'Unknown window {window_id}')
        if window['initial_state'] == 'skipped':
            return {'window': window_id, 'status': 'skipped'}
        attempts = self.attempts(window_id)
        for wid, earlier in self.windows.items():
            if wid == window_id:
                break
            if earlier['initial_state'] == 'planned':
                self.verify_window(wid)
        failed_prompt = None
        blocked = False
        evidence = None
        if attempts:
            _, previous = attempts[-1]
            if previous['status'] == 'completed' and not retry:
                self.verify_window(window_id)
                return previous
            if not retry:
                raise ValueError('Existing live attempt requires resume or explicit retry')
            native = self.native_state(previous)
            if (previous['status'] == 'blocked' and ((native is None and not previous.get('native_call_started')) or
                    (native and native.get('submission_attempted') is False and not native.get('prompt_id')
                     and not native.get('outputs') and not any((self.native_path(previous) / name).exists()
                         for name in ('history.json', 'generated', 'model-generated'))))):
                blocked = True
                evidence = {'pre_submission': True}
            elif (previous['status'] == 'failed' and native and native['status'] == 'failed'
                  and native.get('submission_attempted') is True
                  and native.get('prompt_id') == previous.get('prompt_id') and native['prompt_id']):
                failed_prompt = native['prompt_id']
            else:
                raise ValueError('Live retry requires proven pre-submission blocking or a terminal failed prompt')
            options = SimpleNamespace(cuda_telemetry=self.telemetry, cuda_min_available_mib=4096,
                                      cuda_max_paging_mib=2048)
            native_video.cuda_preflight(native_video.cuda_configuration(options, 83))
            with native_video.ComfyVideo(self.endpoint) as client:
                if failed_prompt:
                    evidence = {'terminal_backend_history': client.terminal_failure(failed_prompt)}
                else:
                    client.require_idle()
        elif retry:
            raise ValueError('No attempt to retry')
        folder, state = self.allocate(window_id, attempts, evidence)
        try:
            native_video.storage((self.project, Path(gettempdir()), self.models),
                                 minimum=native_video.STOP['minimum_free_bytes'])
            self.prepare_carrier(folder, state, window)
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
            end_attempt(state, 'blocked', str(error))
            native_video.write(folder / 'job.json', state)
            return state
        return self.drive(folder, state, failed_prompt, blocked)

    def drive(self, folder, state, failed_prompt=None, blocked=False):
        error = None
        try:
            args = self.arguments(folder, state, failed_prompt, blocked)
            state['native_call_started'] = True
            native_video.write(folder / 'job.json', state)
            native_video.run(args, self.config, self.project, self.endpoint, 'cuda')
        except (OSError, ValueError, RuntimeError, TimeoutError, httpx.HTTPError,
                subprocess.CalledProcessError, BackendExecutionError) as failure:
            error = str(failure)
        return self.reconcile_native(folder, state, error)

    def reconcile_native(self, folder, state, error=None):
        native = self.native_state(state)
        if native and native['status'] == 'completed':
            return self.import_native(folder, state, native)
        if native:
            self.link_native(state, native)
        if native and native['status'] in ('failed', 'corrupt'):
            end_attempt(state, native['status'], error or native.get('error'))
        elif ((native is None and not state.get('native_call_started')) or
              (native and native.get('submission_attempted') is False and not native.get('prompt_id'))):
            end_attempt(state, 'blocked', error or 'Native job did not attempt submission')
        else:
            state.update(status='uncertain', error=error or 'Native job requires reconciliation')
        native_video.write(folder / 'job.json', state)
        return state

    def link_native(self, state, native):
        job = self.native_path(state)
        state.update(prompt_id=native.get('prompt_id'), native_job=str(job),
                     native_submission_attempted=native.get('submission_attempted'),
                     native_receipt_sha256=digest(job / 'job.json'),
                     native_artifacts={name: digest(job / name) for name in
                                       ('workflow.json', 'history.json', 'resources.json', 'resource-summary.json')
                                       if (job / name).is_file()})

    def import_native(self, folder, state, native):
        job = self.native_path(state)
        try:
            if not native.get('prompt_id') or not native.get('outside_mask_verified'):
                raise ValueError('Native completion is missing a prompt or mask verification')
            for name, value in native['outputs'].items():
                path = (job / name).resolve()
                if not path.is_relative_to(job) or digest(path) != value:
                    raise ValueError('Native output hash changed')
            self.link_native(state, native)
            # Persist correlation before publishing any controller-side candidates.
            native_video.write(folder / 'job.json', state)
            return self.finish(folder, state, NativeResult(job, native, state))
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            end_attempt(state, 'corrupt', str(error))
            native_video.write(folder / 'job.json', state)
            return state

    def recover(self, window, folder, state):
        native = self.native_state(state)
        if native and native['status'] == 'completed':
            return self.import_native(folder, state, native)
        if (not native or not native.get('prompt_id') or native['status'] in ('failed', 'corrupt')):
            return self.reconcile_native(folder, state)
        job = self.native_path(state)
        # An interrupted publication can leave whole artifacts in the job root.
        # Preserve them before asking the adapter to recover the known prompt.
        published = [job / name for name in ('generated', 'model-generated', 'source.mp4', 'generated.mp4',
                     'restored-lossless.mp4', 'comparison.mp4', 'report.html') if (job / name).exists()]
        if published:
            archive = job / f'interrupted-publication-{uuid.uuid4().hex}'
            archive.mkdir()
            for item in published:
                item.rename(archive / item.name)
        return self.drive(folder, state)

    def verify_outputs(self, folder, state):
        job = self.native_path(state)
        if digest(job / 'job.json') != state['native_receipt_sha256']:
            raise ValueError('Linked native job receipt changed')
        for name, expected in state['native_artifacts'].items():
            if digest(job / name) != expected:
                raise ValueError(f'Linked native artifact changed: {name}')
        location, outputs = super().verify_outputs(folder, state)
        native = self.native_state(state)
        for output in outputs.values():
            original = job / 'generated' / f'{output["slot"]:03d}.png'
            key = str(original.relative_to(job))
            if digest(original) != native['outputs'][key]:
                raise ValueError('Native source-resolution output hash changed')
            if read_source(original.read_bytes()).tobytes() != read_source(
                    (location / output['candidate']).read_bytes()).tobytes():
                raise ValueError('Controller candidate pixels disagree with native compositing')
        return location, {index: {**output, 'native_job': str(job), 'native_prompt_id': state['prompt_id']}
                          for index, output in outputs.items()}
