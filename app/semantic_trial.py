"""Guarded, offline MLX semantic feasibility trials on macOS."""
import argparse
import fcntl
from fractions import Fraction
import hashlib
from html import escape
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time

GIB = 2**30
ROOT = Path(__file__).resolve().parents[1]
REPO = 'mlx-community/Qwen3-VL-4B-Instruct-4bit'
REVISION = '2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b'
TOTAL = 3109730501
WEIGHT_HASH = '90eeb02604181dbcccd0a30a1f550a4a8928ca7dcbee4aee1449239306cfdfca'
SUITE = ROOT/'projects/pvrs/benchmarks/phase6g1'
ENV = ROOT/'.venv/phase6g1-mlx'
MODEL = SUITE/'models'/REPO.split('/')[-1]


def verify_checkpoint():
    receipt = json.loads((SUITE/'model-provenance.json').read_text())
    if (receipt['repository'], receipt['revision'], receipt['total_bytes']) != (REPO, REVISION, TOTAL):
        raise ValueError('Checkpoint receipt does not match the approved model')
    files = receipt['files']
    if files['model.safetensors']['sha256'] != WEIGHT_HASH or sum(f['bytes'] for f in files.values()) != TOTAL:
        raise ValueError('Checkpoint receipt failed pinned file checks')
    if set(files) != {path.name for path in MODEL.iterdir() if not path.name.startswith('.')}:
        raise ValueError('Checkpoint directory differs from the verified inventory')
    for name, file in files.items():
        path = MODEL/name
        if (path.parent != MODEL or path.is_symlink() or not path.is_file()
                or path.stat().st_nlink != 1 or path.stat().st_size != file['bytes']):
            raise ValueError(f'Unexpected checkpoint file: {path}')
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != file['sha256']:
                raise ValueError(f'Checkpoint checksum changed: {path}')



def system_sample(path):
    def read(*args):
        return subprocess.check_output(args, text=True, timeout=5).strip()

    swap = re.search(r'used = ([\d.]+)([KMG])', read('sysctl', 'vm.swapusage'))
    if not swap:
        raise ValueError('Unreadable swap telemetry')
    used = int(float(swap[1]) * 1024 ** ('KMG'.index(swap[2])+1))
    vm = read('vm_stat')
    return {'epoch': time.time(), 'free_disk_bytes': shutil.disk_usage(path).free,
            'pressure': int(read('sysctl', '-n', 'kern.memorystatus_vm_pressure_level')),
            'swap_bytes': used,
            'vm': {name: int(value) for name, value in re.findall(r'^([^\n:]+):\s+(\d+)\.', vm, re.M)}}


def gate(sample, initial, pressure_count, rss=0):
    if sample['free_disk_bytes'] < 20*GIB:
        return 'free disk below 20 GiB'
    if sample['swap_bytes']-initial['swap_bytes'] >= GIB//2:
        return 'swap increased by at least 512 MiB'
    if pressure_count >= 3:
        return 'sustained non-normal memory pressure'
    if rss > 8*GIB:
        return 'worker RSS exceeded 8 GiB'
    return None


def generator_running():
    output = subprocess.check_output(['ps', '-ax', '-o', 'command='], text=True, timeout=5)
    return any(re.search(r'(?:[Cc]omfyUI[/ ]|comfyui (?:start|run)|python\S* .*\bmain\.py\b|diffusion_pipe)', row)
               for row in output.splitlines())


def preflight(path, acquisition=False, follow_on=False):
    initial = None
    count, interval = (2, 2) if follow_on else (4, 20)
    with path.open('x') as log:
        for i in range(count):
            sample = system_sample(path.parent)
            log.write(json.dumps(sample)+'\n')
            log.flush()
            if initial is None:
                initial = sample
            minimum = (27 if acquisition else 20)*GIB
            if (sample['pressure'] != 1 or sample['swap_bytes'] > 2*GIB
                    or sample['swap_bytes'] > initial['swap_bytes'] or sample['free_disk_bytes'] < minimum
                    or generator_running()):
                raise RuntimeError('Resource preflight failed. See '+str(path))
            if i+1 < count:
                time.sleep(interval)
    return sample


def worker(request, output):
    import mlx.core as mx
    from mlx_vlm import load, stream_generate
    from mlx_vlm.prompt_utils import apply_chat_template

    started = time.monotonic()
    model, processor = load(str(MODEL))
    print(json.dumps({'load_seconds': time.monotonic()-started}), flush=True)
    images = request['images']
    prompt = apply_chat_template(processor, model.config, request['prompt'], num_images=len(images))
    started = time.monotonic()
    first = None
    settings = {}
    if request.get('constrained'):
        from mlx_vlm.structured import build_json_schema_logits_processor
        schema = json.loads((ROOT/'docs/semantic-repair-plan.schema.json').read_text())
        settings['logits_processors'] = [build_json_schema_logits_processor(processor.tokenizer, schema)]
    with output.open('x') as stream:
        for token in stream_generate(model, processor, prompt, image=images,
                                     max_tokens=request['max_tokens'], temperature=0, **settings):
            if first is None:
                first = time.monotonic()-started
            stream.write(token.text)
            stream.flush()
    print(json.dumps({'first_token_seconds': first, 'generation_seconds': time.monotonic()-started,
                      'mlx_peak_bytes': mx.get_peak_memory(), 'prompt_tokens': token.prompt_tokens,
                      'generated_tokens': token.generation_tokens}), flush=True)


def terminate(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def supervise(directory, request, baseline, worker_script=Path(__file__).resolve()):
    start = time.monotonic()
    (directory/'request.json').write_text(json.dumps(request, indent=2))
    env = {**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
           'HF_HUB_DISABLE_TELEMETRY': '1', 'DO_NOT_TRACK': '1'}
    status = {'status': 'failed'}
    metrics = directory/'worker.jsonl'
    try:
        with metrics.open('x') as events, (directory/'stderr.txt').open('x') as errors, (
                directory/'resources.jsonl').open('x') as samples:
            process = subprocess.Popen(
                ['/usr/bin/sandbox-exec', '-p', '(version 1) (allow default) (deny network*)',
                 str(ENV/'bin/python'), str(worker_script), 'worker', str(directory)],
                stdout=events, stderr=errors, env=env, start_new_session=True)
            pressure_count = 0
            try:
                while process.poll() is None:
                    sample = system_sample(directory)
                    reading = subprocess.run(['ps', '-o', 'rss=', '-p', str(process.pid)],
                                             capture_output=True, text=True, timeout=5)
                    if process.poll() is not None:
                        break
                    rss = int(reading.stdout.strip())*1024
                    samples.write(json.dumps({**sample, 'rss_bytes': rss})+'\n')
                    samples.flush()
                    pressure_count = pressure_count+1 if sample['pressure'] != 1 else 0
                    reason = gate(sample, baseline, pressure_count, rss)
                    if reason:
                        raise RuntimeError(reason)
                    elapsed = time.monotonic()-start
                    if elapsed > 180 or (elapsed > 90 and 'load_seconds' not in metrics.read_text()):
                        raise TimeoutError('model load or trial timeout')
                    time.sleep(2)
                if process.returncode != 0:
                    raise RuntimeError(f'worker exited with code {process.returncode}')
                if not (directory/'raw.txt').read_text().strip():
                    raise RuntimeError('worker returned no semantic text')
                status['status'] = 'completed'
            finally:
                terminate(process)
    except BaseException as error:
        status['error'] = str(error) or type(error).__name__
        raise
    finally:
        status['wall_seconds'] = time.monotonic()-start
        (directory/'status.json').write_text(json.dumps(status, indent=2))
        with (directory/'recovery.jsonl').open('x') as recovered:
            for delay in (0, 30):
                time.sleep(delay)
                recovered.write(json.dumps(system_sample(directory))+'\n')
                recovered.flush()


CASES = {
    'smoke': ('a-scene', (0,)),
    'a-scene': ('a-scene', (0,)),
    'a-damage': ('b-damaged', (0,)),
    'a-boundary': ('f-boundary', (2,)),
    'b-target': ('f-boundary', (0,)),
    'b-mask': ('c-reference', (0,)),
    'b-earlier': ('c-reference', (0, 1)),
    'b-both': ('c-reference', (0, 1, 2)),
    'c-sparse': ('d-sparse', (0, 1, 2)),
    'c-dense': ('d-dense', (0, 1, 2, 3, 4)),
    'd-unknown': ('e-uncertain', (0, 1, 2)),
    'd-unknown-labeled': ('e-uncertain', (0, 1, 2)),
    'd-cut': ('g-cut', (0, 1, 2, 3)),
    'b-both-repeat': ('c-reference', (0, 1, 2)),
    'b-both-constrained': ('c-reference', (0, 1, 2)),
}


def request_for(name):
    case, order = CASES[name]
    folder = SUITE/'inputs'/case
    records = json.loads((folder/'inputs.json').read_text())
    inputs = [records[i] for i in order]
    images = [folder/item['file'] for item in inputs]
    for path, item in zip(images, inputs):
        if path.parent != folder or hashlib.sha256(path.read_bytes()).hexdigest() != item['input_sha256']:
            raise ValueError(f'Input hash or path mismatch: {path}')
    labels = '; '.join(f"{i+1}: {item['role']} frame {item['index']} at {item['pts']} s crop={item['crop']}"
                       for i, item in enumerate(inputs))
    prompt = ('Describe primary objects, exact visible geometry, relative positions, background, colors, '
              'and clearly separate observable facts from uncertain inference.')
    if name == 'd-unknown-labeled':
        prompt += (' The opaque rectangle at source pixels x=237–297 and y=126–172 is an artificial '
                   'occlusion in every input. Those inputs contain no direct evidence of what lies behind it.')
    if name != 'smoke':
        schema = (ROOT/'docs/semantic-repair-plan.schema.json').read_text()
        prompt += (' Analyze motion and masked reconstruction only when supported. Overlay marks damage. '
                   'Propose concrete positive and negative repair prompts, preserve unaffected pixels and '
                   'clean frames, and cite evidence using the supplied frame indices. '
                   'Return exactly one JSON object conforming to this schema without markdown: '
                   + json.dumps(json.loads(schema), separators=(',', ':')))
    return {'images': list(map(str, images)), 'inputs': inputs, 'prompt': prompt+'\nOrdered inputs: '+labels,
            'repo': REPO, 'revision': REVISION, 'temperature': 0, 'constrained': name.endswith('-constrained'),
            'max_tokens': 160 if name == 'smoke' else 768}


def validate_plan(raw, inputs, schema):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate key: {key}')
            result[key] = value
        return result

    def invalid(value):
        raise ValueError(f'Nonfinite constant: {value}')

    def finite(value):
        number = float(value)
        return number if math.isfinite(number) else invalid(value)

    try:
        plan = json.loads(raw, object_pairs_hook=unique, parse_constant=invalid, parse_float=finite)
    except ValueError as error:
        return None, [str(error)]
    from jsonschema import Draft202012Validator

    errors = [f'{list(error.path)}: {error.message}' for error in Draft202012Validator(schema).iter_errors(plan)]
    if errors:
        return plan, errors
    return plan, evidence_errors(plan, inputs)


def evidence_errors(plan, inputs):
    errors = []
    expected = {(row['index'], Fraction(row['pts'])) for row in inputs}
    actual = {(row['index'], Fraction(row['pts'])) for row in plan['frames']}
    if actual != expected or len(actual) != len(plan['frames']):
        errors.append('Frame indices or timestamps do not match input manifest')
    indices = {index for index, _ in expected}
    claims = [*plan['observed_objects'], *plan['spatial_relationships'], *plan['motion']]
    for group in plan['masked_region'].values():
        claims.extend(group)
    if any(not set(claim['evidence_frames']) <= indices for claim in claims):
        errors.append('A claim cites a frame absent from the inputs')
    return errors


def report():
    schema = json.loads((ROOT/'docs/semantic-repair-plan.schema.json').read_text())
    expectations = json.loads((SUITE/'inputs/review-only.json').read_text())
    notes_path = SUITE/'manual-review.json'
    notes = json.loads(notes_path.read_text()) if notes_path.exists() else {}
    provenance_path = SUITE/'model-provenance.json'
    provenance = json.loads(provenance_path.read_text()) if provenance_path.exists() else {}
    sections = {}
    trials = {}

    def rows(path):
        if not path.exists():
            return []
        items = []
        for line in path.read_text().splitlines():
            try:
                items.append(json.loads(line))
            except ValueError:
                continue
        return items

    for name, (case, _) in CASES.items():
        directory = SUITE/'trials'/name
        request_path = directory/'request.json'
        status_path = directory/'status.json'
        status = json.loads(status_path.read_text()) if status_path.is_file() else {}
        if not request_path.is_file():
            if directory.is_dir():
                trials[name] = {'status': status, 'baseline': rows(directory/'baseline.jsonl')}
                sections[name] = f'<section><h2>{name}</h2><pre>{escape(json.dumps(status, indent=2))}</pre></section>'
            continue
        req = json.loads(request_path.read_text())
        raw = (directory/'raw.txt').read_text() if (directory/'raw.txt').is_file() else ''
        plan, errors = (None, []) if name == 'smoke' else validate_plan(raw, req['inputs'], schema)
        telemetry = rows(directory/'resources.jsonl')
        trials[name] = {'status': status, 'json_errors': errors, 'plan': plan, 'review': notes.get(name),
                        'worker': rows(directory/'worker.jsonl'), 'peak_rss_bytes': max(
                            (row['rss_bytes'] for row in telemetry), default=None),
                        'baseline': rows(directory/'baseline.jsonl'),
                        'resources': telemetry, 'recovery': rows(directory/'recovery.jsonl')}
        figures = ''.join(
            f'<figure><img src="{escape(os.path.relpath(path, SUITE), quote=True)}" alt="{escape(row["role"])}">'
            f'<figcaption>{escape(row["role"])} · {row["index"]} · {row["pts"]} s</figcaption></figure>'
            for path, row in zip(req['images'], req['inputs']))
        measurements = {k: v for k, v in trials[name].items() if k not in ('plan', 'baseline', 'resources', 'recovery')}
        measurements['peak_swap_bytes'] = max((row['swap_bytes'] for row in telemetry), default=None)
        baseline = trials[name]['baseline']
        if baseline and telemetry:
            measurements['swap_growth_bytes'] = max(0, measurements['peak_swap_bytes']-baseline[-1]['swap_bytes'])
            measurements['minimum_free_disk_bytes'] = min(row['free_disk_bytes'] for row in telemetry)
        measurements['pressure_levels'] = sorted({row['pressure'] for row in telemetry})
        measurements['recovery_samples'] = trials[name]['recovery']
        trials[name]['request'] = req
        sections[name] = (
            f'<section><h2>{name}</h2><div class="images">{figures}</div><h3>Reviewer expectation</h3>'
            f'<p>{escape(expectations[case])}</p><h3>Raw response</h3><pre>{escape(raw)}</pre>'
            f'<h3>Parsed plan</h3><pre>{escape(json.dumps(plan, indent=2))}</pre>'
            f'<h3>Validation, reviewer findings and measurements</h3>'
            f'<pre>{escape(json.dumps(measurements, indent=2))}</pre></section>')
    (SUITE/'live-results.json').write_text(json.dumps({'model': provenance, 'trials': trials}, indent=2))
    output = SUITE/'live-review.html'
    headings = {'smoke': 'Smoke test', 'a': 'A · Scene and damage', 'b': 'B · Reference comparison',
                'c': 'C · Sparse versus dense motion', 'd': 'D · Reliability controls'}
    grouped = ''.join(f'<h2>{title}</h2><main>'+''.join(
        section for name, section in sections.items() if name.split('-', 1)[0] == prefix
    )+'</main>' for prefix, title in headings.items()
                      if any(name.split('-', 1)[0] == prefix for name in sections))
    output.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Phase 6G.2 local VLM</title>'
        '<style>body{font:15px system-ui;margin:2rem}main{display:grid;gap:1rem;'
        'grid-template-columns:repeat(auto-fit,minmax(min(100%,390px),1fr))}section{min-width:0;border:1px solid #aaa;'
        'padding:1rem}.images{display:flex;flex-wrap:wrap}figure{margin:.3rem}img{width:135px}pre{white-space:pre-wrap;'
        'overflow-wrap:anywhere}</style><h1>Phase 6G.2 local VLM</h1><p>Qwen3-VL 4B, MLX 4-bit, ordered still images.</p>'
        '<p><a href="live-results.json">Machine-readable results and full resource traces</a></p>'
        '<h2>Phase 6E prompt baseline</h2>'
        '<p>Repair the damaged area of the sailboat and lake scene. Preserve the original sailboat geometry, '
        'shoreline, horizon, colors and motion.</p>' + grouped + '</html>')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('preflight', 'worker', 'run', 'report'))
    parser.add_argument('values', nargs='*')
    args = parser.parse_args()
    if args.action == 'worker':
        directory = Path(args.values[0])
        worker(json.loads((directory/'request.json').read_text()), directory/'raw.txt')
    elif args.action == 'preflight':
        preflight(Path(args.values[0]), acquisition=True)
    elif args.action == 'report':
        print(report())
    else:
        names = args.values
        if not names or any(name not in CASES for name in names):
            parser.error('Choose existing trial names')
        if 'smoke' in names and len(names) != 1:
            parser.error('Run and review the smoke test separately')
        smoke = SUITE/'trials/smoke/status.json'
        if names != ['smoke'] and (
                not smoke.is_file() or json.loads(smoke.read_text())['status'] != 'completed'):
            parser.error('Complete and review the smoke test first')
        trials = SUITE/'trials'
        trials.mkdir(parents=True, exist_ok=True)
        with (trials/'lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            verify_checkpoint()
            for i, name in enumerate(names):
                print(f'Starting {name}', flush=True)
                directory = trials/name
                directory.mkdir()
                try:
                    baseline = preflight(directory/'baseline.jsonl', follow_on=i > 0)
                except Exception as error:
                    (directory/'status.json').write_text(json.dumps({'status': 'blocked', 'error': str(error)}))
                    raise
                supervise(directory, request_for(name), baseline)



if __name__ == '__main__':
    main()
