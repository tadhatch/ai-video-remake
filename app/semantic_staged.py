"""Local, experimental evidence-grounded semantic benchmark."""
import argparse
import fcntl
from hashlib import sha256
from html import escape
import json
import os
import re
from pathlib import Path
import sys
import time

from PIL import Image, ImageDraw

# The supervisor launches this script by path inside the isolated environment.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import semantic_trial as trial


SUITE = trial.SUITE.parent/'phase6g3'
CASES = {
    'target': 'b-target', 'references': 'b-both', 'boundary': 'a-boundary',
    'sparse': 'c-sparse', 'dense': 'c-dense', 'unknown': 'd-unknown-labeled', 'cut': 'd-cut',
}
REPRESENTATIONS = {
    'A': 'colored overlay', 'B': 'damaged target plus binary mask',
    'C': 'thin labeled region outline', 'D': 'full context plus crop', 'E': 'text coordinates',
}
POLICY = ('Preserve unaffected pixels, clean frames, visible edges, foreground/background boundaries, '
          'original color and texture, motion continuity, and unrelated scene content. '
          'Keep all edits inside the authoritative mask.')
NEGATIVE = 'Annotation colors, mask outlines, opaque missing-data marks, unsupported objects or geometry.'
TEXT = {'type': 'string', 'minLength': 1}


def record(**fields):
    return {'type': 'object', 'properties': fields, 'required': list(fields), 'additionalProperties': False}


def array(item, maximum, minimum=0):
    return {'type': 'array', 'items': item, 'maxItems': maximum, 'minItems': minimum}


OBSERVATION = record(id={'enum': ['O01', 'O02', 'O03', 'O04']}, image=TEXT, element=TEXT,
                     geometry=TEXT, appearance=TEXT, position=TEXT, edge=TEXT, motion=TEXT, limitation=TEXT)
CLASSIFICATIONS = ('reference-supported', 'geometry-inferred', 'ambiguous', 'unsupported')
INFERENCE = record(id={'enum': ['I01', 'I02']}, evidence=array(TEXT, 4, 1), support={'enum': list(CLASSIFICATIONS)},
                   layer={'enum': ['foreground', 'background']}, geometry=TEXT, appearance=TEXT, motion=TEXT)
EVIDENCE = record(observations=array(OBSERVATION, 4, 1))
REASONING = record(inferences=array(INFERENCE, 2), alternatives=array(TEXT, 2), uncertainties=array(TEXT, 2),
                   abstain={'type': 'boolean'})
INSTRUCTIONS = record(instructions=array(record(inference=TEXT, text=TEXT), 2, 1))


def read(path):
    return json.loads(path.read_text())


def write(path, payload):
    with path.open('x') as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inputs(case, representation, output):
    """Materialize exact ordered inputs without copying scores or target truth."""
    from app.semantic_trial import request_for

    output.mkdir()
    folder = trial.SUITE/'inputs'
    if case in {'target', 'references', 'boundary'}:
        mask_home = folder/'f-boundary'
        base, mask, crop = read(mask_home/'inputs.json')
        clean_refs = read((folder/'c-reference'/'inputs.json'))[1:]
        box = (142, 96, 175, 125)
        mask_sha = mask['input_sha256']
        if digest(mask_home/mask['file']) != mask_sha:
            raise ValueError('Authoritative mask fixture changed')
        with Image.open(mask_home/mask['file']) as alpha:
            if alpha.getbbox() != box or sum(alpha.histogram()[1:255]):
                raise ValueError('Authoritative mask does not match the fixture region')
        records = [(mask_home, base, 'damaged target', 'scene-1')]
        if representation == 'A':
            overlay = folder/'b-damaged'
            records = [(overlay, read(overlay/'inputs.json')[0], 'overlay target', 'scene-1')]
        if representation == 'B':
            records.append((mask_home, mask, 'binary mask', 'scene-1'))
        if representation == 'D':
            records.append((mask_home, crop, 'target crop', 'scene-1'))
        if case == 'references':
            records.extend((folder/'c-reference', row, f'{label} clean reference', 'scene-1')
                           for row, label in zip(clean_refs, ('earlier', 'later')))
    else:
        baseline = request_for(CASES[case])
        records = []
        for path, row in zip(baseline['images'], baseline['inputs']):
            source = Path(path)
            role = row['role']
            scene = 'scene-2' if role == 'cut-brick' else 'scene-1'
            records.append((source.parent, row, role, scene))
        box = (237, 126, 298, 173) if case == 'unknown' else (142, 96, 175, 125)
        if case == 'cut':
            box, mask_sha = None, None
        elif case == 'unknown':
            # The opaque region is a synthetic control defined by coordinates.
            mask_sha = None
        else:
            mask_sha = read((folder/'f-boundary/inputs.json'))[1]['input_sha256']
    manifest = []
    for number, (home, row, role, scene) in enumerate(records, 1):
        if case in {'target', 'references', 'boundary'}:
            name = {'binary mask': 'M01', 'target crop': 'F04', 'earlier clean reference': 'F02',
                    'later clean reference': 'F03'}.get(role, 'F01')
        elif case in {'sparse', 'dense'}:
            name = f"F{(18, 30, 40, 48, 57).index(row['index'])+1:02}"
        else:
            name = f'F{number:02}'
        source = home/row['file']
        if digest(source) != row['input_sha256']:
            raise ValueError('Staged image differs from the saved fixture manifest')
        target = output/f'{name}.png'
        transformation = 'fixture PNG copied unchanged'
        if case in {'target', 'references', 'boundary'} and representation == 'C' and number == 1:
            with Image.open(source) as image:
                annotate = ImageDraw.Draw(image)
                x, y, right, bottom = box
                annotate.rectangle((x-1, y-1, right, bottom), outline='white')
                annotate.text((right+2, y), 'R01', fill='white')
                image.save(target)
            transformation = 'one-pixel white outline outside the mask bounds and R01 text to its right'
        else:
            target.write_bytes(source.read_bytes())
        manifest.append({'id': name, 'image': str(target), 'index': row['index'], 'pts': row['pts'],
                         'source_sha256': row['source_pixels_sha256'], 'original_image_sha256': row['input_sha256'],
                         'image_sha256': digest(target), 'crop': row['crop'], 'role': role, 'scene': scene,
                         'mask': 'M01' if role in {'damaged target', 'overlay target', 'binary mask', 'target crop',
                                                  'damaged', 'unknown'} else None,
                         'transformation': transformation})
    region = {'id': 'R01', 'mask': 'M01', 'bounds_half_open': box, 'mask_sha256': mask_sha} if box else None
    return {'case': case, 'representation': representation, 'images': manifest, 'region': region}


def evidence_prompt(manifest, screen=False):
    labels = ', '.join(f"{row['id']} {row['role']} {row['scene']}" for row in manifest['images'])
    region = manifest['region']
    coordinates = f"R01 bounds in source pixels {region['bounds_half_open']}." if region else 'No restoration target.'
    precision = (' Focus on real visible features. Use a concrete visible element name in each observation; omit a row '
                 'if you cannot name one. At R01 distinguish intact visible edges from the occluded interior. '
                 'Use one target observation and one per clean reference when possible.' if not screen else '')
    if manifest['case'] == 'boundary':
        precision += (' Focus separately on intact foreground and background edges at the boundary of R01. '
                      'Name each visible edge direction and where it enters or leaves R01.')
    return (f'Images in supplied order: {labels}. {coordinates} Mask pixels, colored overlays, outlines and '
            'solid missing-data patches are application annotations, never objects or colors of the scene. '
            'Report up to three brief observations of ONLY visible objects, edges, colors, positions or motion. '
            'Separate target and clean-reference observations. Cite exact image IDs (never ordinal numbers); '
            'use O01, O02, O03 as observation IDs. Do not cite a binary mask as visual evidence. '
            'Use short phrases and "unknown" or "none" where needed. No repair guesses or prompts.'+precision)


def parse(raw, schema):
    from jsonschema import Draft202012Validator

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate JSON key {key}')
            result[key] = value
        return result

    try:
        def invalid(token):
            raise ValueError(f'Invalid JSON constant {token}')

        parsed = json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)
    except ValueError as exc:
        return None, [str(exc)]
    errors = [error.message for error in Draft202012Validator(schema).iter_errors(parsed)]
    return parsed, errors


def resolve_evidence(parsed, manifest):
    images = {row['id']: row for row in manifest['images'] if row['role'] != 'binary mask'}
    resolved, errors = {}, []
    for observation in parsed['observations']:
        oid, image = observation['id'], observation['image']
        if oid in resolved or image not in images:
            errors.append(f'{oid}: repeated observation ID or unavailable evidence {image}')
        else:
            resolved[oid] = {**observation, 'resolved_image': images[image]}
    return resolved, errors


def empty_observations(observations):
    return [row['id'] for row in observations
            if row.get('element', '').strip().lower() in {'', 'none', 'unknown', 'not visible'}]


def check_reasoning(parsed, resolved):
    seen, errors, conflicts = set(), [], []
    for inference in parsed['inferences']:
        iid, refs = inference['id'], inference['evidence']
        if iid in seen or any(ref not in resolved for ref in refs):
            errors.append(f'{iid}: repeated inference ID or unaccepted evidence reference')
        elif len({resolved[ref]['resolved_image']['scene'] for ref in refs}) != 1:
            conflicts.append(f'{iid}: crosses a scene cut')
        elif inference['support'] == 'reference-supported' and not any(
                'clean' in resolved[ref]['resolved_image']['role'] for ref in refs):
            errors.append(f'{iid}: claimed reference support without a clean evidence input')
        seen.add(iid)
    return errors, conflicts


def candidates(evidence, reasoning, accepted):
    eligible = {item['id']: item for item in reasoning['inferences']
                if item['support'] in {'reference-supported', 'geometry-inferred'}}
    if reasoning['abstain'] or not accepted or len(set(accepted)) != len(accepted) or any(
            key not in eligible for key in accepted):
        raise ValueError('No prompt may be produced from abstained or unreviewed inferences')
    selected = [eligible[key] for key in accepted]
    errors, conflicts = check_reasoning({'inferences': selected}, evidence)
    if errors or conflicts:
        raise ValueError('Reviewed inferences no longer pass evidence validation')
    result = [{'inference': row['id'], 'evidence': row['evidence'],
               'text': f"Continue the {row['layer']} within R01: {row['geometry']}. Match {row['appearance']}."
                       + (f" Preserve {row['motion']}." if row['motion'] not in ('none', 'unknown') else '')}
              for row in selected]
    if any(ref not in evidence for row in result for ref in row['evidence']):
        raise ValueError('Cannot publish an unresolved evidence link')
    return {'status': 'validated candidate', 'positive': ' '.join([
                POLICY, 'Leave uncertain details unspecified.', *(row['text'] for row in result)]),
            'negative': NEGATIVE, 'instructions': result,
            'uncertainties': reasoning['uncertainties'], 'accepted': accepted}


def infer(model, processor, prompt, images, schema, output, stage):
    import mlx.core as mx
    from mlx_vlm import stream_generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.structured import build_json_schema_logits_processor

    rendered = apply_chat_template(processor, model.config, prompt, num_images=len(images))
    processor_fn = build_json_schema_logits_processor(processor.tokenizer, schema)
    started = time.monotonic()
    first = token = None
    with output.open('x') as raw:
        for token in stream_generate(model, processor, rendered, image=images or None, max_tokens=400,
                                     temperature=0, logits_processors=[processor_fn]):
            if first is None:
                first = time.monotonic()-started
            raw.write(token.text)
            raw.flush()
    print(json.dumps({'case': output.parent.name, 'stage': stage, 'first_token_seconds': first,
                      'seconds': time.monotonic()-started, 'mlx_peak_bytes': mx.get_peak_memory(),
                      'generated_tokens': token.generation_tokens if token is not None else 0}), flush=True)
    return parse(output.read_text(), schema)


def reasoning_prompt(manifest, resolved):
    evidence = [{key: value for key, value in row.items() if key != 'resolved_image'} for row in resolved.values()]
    pictures = ', '.join(f"{row['id']} {row['role']} {row['scene']}" for row in manifest['images'])
    return (f'Images in order: {pictures}. Target region: {manifest["region"] and "R01"}. '
            'Annotations, colored outlines, masks and opaque patches are not scene content. The supplied observations '
            'may be mistaken. Propose at most two brief hypotheses for the missing region only. Cite O IDs. '
            'Consider foreground and background separately; describe local geometry continuation, appearance and motion. '
            'Classify support as reference-supported, geometry-inferred, ambiguous, or unsupported. '
            'Never transfer across scenes. If no missing region or inadequate evidence, abstain. Mention uncertainty. '
            'No generation prompts. Observations: '+json.dumps(evidence, ensure_ascii=False))


def run_case(model, processor, manifest, folder, evidence_only):
    images = [row['image'] for row in manifest['images']]
    for row in manifest['images']:
        path = Path(row['image'])
        if path.resolve().parent != folder/'images' or digest(path) != row['image_sha256']:
            raise ValueError('Staged image path or hash changed')
    prompt = evidence_prompt(manifest, evidence_only)
    write(folder/'evidence-request.json', {'prompt': prompt, 'images': images})
    observation, errors = infer(model, processor, prompt, images, EVIDENCE, folder/'evidence.txt', 'evidence')
    result = {'status': 'invalid structured response', 'evidence': observation, 'evidence_errors': errors}
    if not errors:
        resolved, errors = resolve_evidence(observation, manifest)
        result.update(resolved=resolved, evidence_errors=errors,
                      status='invalid evidence reference' if errors else 'human review required')
        empty = empty_observations(observation['observations'])
        if empty:
            result['status'] = 'insufficient evidence'
            result['empty_observations'] = empty
        if not errors and not empty and not evidence_only:
            prompt = reasoning_prompt(manifest, resolved)
            write(folder/'reasoning-request.json', {'prompt': prompt, 'images': images})
            reason, errors = infer(model, processor, prompt, images, REASONING, folder/'reasoning.txt', 'reasoning')
            result.update(reasoning=reason, reasoning_errors=errors)
            if errors:
                result['status'] = 'invalid structured response'
            else:
                errors, conflicts = check_reasoning(reason, resolved)
                result['reasoning_errors'] = errors+conflicts
                if errors:
                    result['status'] = 'invalid evidence reference'
                elif conflicts:
                    result['status'] = 'conflicting observations'
                elif reason['abstain'] or not reason['inferences']:
                    result['status'] = 'insufficient evidence'
                elif manifest['region'] is None:
                    result['status'] = 'unsupported reconstruction'
                    result['reasoning_errors'].append('No target region is authorized in this control')
                elif all(row['support'] in {'ambiguous', 'unsupported'} for row in reason['inferences']):
                    result['status'] = 'unsupported reconstruction'
    write(folder/'result.json', result)
    return result


def instruction_case(model, processor, source, folder, review):
    source_receipt = source/'result.json'
    if digest(source_receipt) != review['result_sha256']:
        raise ValueError('Reviewed reasoning receipt changed')
    result = read(source_receipt)
    if result['status'] != 'human review required' or result.get('reasoning_errors'):
        raise ValueError('Only reference-valid reasoning can be reviewed for instruction generation')
    deterministic = candidates(result['resolved'], result['reasoning'], review['accepted'])
    write(folder/'deterministic.json', deterministic)
    selected = set(review['accepted'])
    reduced = [row for row in result['reasoning']['inferences'] if row['id'] in selected]
    evidence_ids = {ref for item in reduced for ref in item['evidence']}
    observations = [{key: value for key, value in result['resolved'][ref].items() if key != 'resolved_image'}
                    for ref in sorted(evidence_ids)]
    prompt = ('Write one short repair instruction per accepted inference ID. Do not add any claims, infer unseen '
              'content or contradict any uncertainty. The host supplies preservation and negative instructions. '
              'Do not make missing-data colors, outlines or masks into objects. Inputs: '
              +json.dumps({'observations': observations, 'accepted_inferences': reduced,
                           'uncertainties': result['reasoning']['uncertainties']}, ensure_ascii=False))
    write(folder/'instruction-request.json', {'prompt': prompt, 'images': []})
    proposed, errors = infer(model, processor, prompt, [], INSTRUCTIONS, folder/'instructions.txt', 'instruction')
    if not errors:
        ids = [row['inference'] for row in proposed['instructions']]
        if len(ids) != len(set(ids)) or not set(ids) <= selected:
            errors.append('VLM proposed instructions outside the accepted inference set')
    links = {row['inference']: row['evidence'] for row in deterministic['instructions']}
    write(folder/'result.json', {'status': 'invalid structured response' if errors else 'human review required',
                                 'errors': errors, 'proposed': proposed, 'evidence_links': links,
                                 'preservation': POLICY, 'negative': NEGATIVE,
                                 'review_origin': review.get('origin'), 'source': str(source)})


def worker(directory):
    from mlx_vlm import load

    request = read(directory/'request.json')
    started = time.monotonic()
    model, processor = load(str(trial.MODEL))
    print(json.dumps({'load_seconds': time.monotonic()-started}), flush=True)
    with (directory/'raw.txt').open('x') as log:
        for item in request['cases']:
            folder = directory/item['name']
            if 'source' in item:
                instruction_case(model, processor, Path(item['source']), folder, item['review'])
            else:
                run_case(model, processor, read(folder/'manifest.json'), folder, request['evidence_only'])
            log.write(item['name']+' '+read(folder/'result.json')['status']+'\n')
            log.flush()


def run(batch, representation, cases, screen=False, review_file=None, follow_on=False):
    if not batch or not re.fullmatch(r'[a-z0-9-]+', batch) or not cases:
        raise ValueError('Choose a new batch name and at least one case')
    SUITE.mkdir(parents=True, exist_ok=True)
    with (trial.SUITE/'trials/lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trial.verify_checkpoint()
        folder = SUITE/batch
        folder.mkdir()
        request = {'cases': [], 'evidence_only': screen, 'repo': trial.REPO, 'revision': trial.REVISION,
                   'temperature': 0, 'max_tokens_per_pass': 400}
        for label in cases:
            if review_file:
                entry = read(review_file)[label]
                source, review = Path(entry['source']).resolve(strict=True), entry['review']
                if not source.is_relative_to(SUITE) or label not in CASES:
                    raise ValueError('Instruction review must name a saved local benchmark case')
                (folder/label).mkdir()
                request['cases'].append({'name': label, 'source': str(source), 'review': review})
            else:
                case_name, _, arm = label.partition(':')
                arm = arm or representation
                if case_name not in CASES or arm not in REPRESENTATIONS:
                    raise ValueError('Unknown benchmark case or representation')
                name = f'{case_name}-{arm}' if screen else case_name
                item = folder/name
                item.mkdir()
                write(item/'manifest.json', inputs(case_name, arm, item/'images'))
                request['cases'].append({'name': name})
        try:
            baseline = trial.preflight(folder/'baseline.jsonl', follow_on=follow_on)
        except Exception as error:
            write(folder/'status.json', {'status': 'resource failure', 'error': str(error)})
            raise
        try:
            trial.supervise(folder, request, baseline, worker_script=Path(__file__).resolve())
        except Exception as error:
            message = str(error)
            guard_terms = ('swap', 'RSS', 'disk', 'pressure', 'timeout', 'telemetry')
            status = 'resource failure' if any(term in message for term in guard_terms) else 'human review required'
            write(folder/'outcome.json', {'status': status, 'error': message})
            raise


def dashboard():
    baseline = read(trial.SUITE/'live-results.json')['trials']
    expectation = read(trial.SUITE/'inputs/review-only.json')
    notes_path = SUITE/'review.json'
    comments = read(notes_path) if notes_path.exists() else {}
    sections = []
    results = {}
    hardware = []
    for folder in sorted(path for path in SUITE.iterdir() if path.is_dir()):
        batch = {'cases': {}}
        results[folder.name] = batch
        for name in ('worker.jsonl', 'baseline.jsonl', 'resources.jsonl', 'recovery.jsonl'):
            path = folder/name
            if path.exists():
                rows = []
                for line in path.read_text().splitlines():
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        continue
                batch[name] = rows
        for name in ('status', 'outcome'):
            if (folder/(name+'.json')).exists():
                batch[name] = read(folder/(name+'.json'))
        samples = batch.get('resources.jsonl', [])
        if samples:
            rss = max(sample['rss_bytes'] for sample in samples)/(2**30)
            prior_swap = batch.get('baseline.jsonl', samples)[-1]['swap_bytes']
            swap = max(0, max(sample['swap_bytes'] for sample in samples)-prior_swap)/(2**20)
            mlx = max((event.get('mlx_peak_bytes', 0) for event in batch.get('worker.jsonl', [])), default=0)/(2**30)
            wall = batch.get('status', {}).get('wall_seconds')
            hardware.append(f'<tr><th>{escape(folder.name)}</th><td>{rss:.2f}</td><td>{mlx:.2f}</td>'
                            f'<td>{swap:.0f}</td><td>{wall if wall is not None else "running"}</td></tr>')
        for case in sorted(path for path in folder.iterdir() if path.is_dir()):
            if not (case/'result.json').exists():
                continue
            row = read(case/'result.json')
            batch['cases'][case.name] = row
            prompt = case/'deterministic.json'
            if prompt.exists():
                row['deterministic'] = read(prompt)
            row['review'] = comments.get(f'{folder.name}/{case.name}')
            figures, original, expected = '', '', ''
            manifest_path = case/'manifest.json'
            if manifest_path.exists():
                manifest = read(manifest_path)
                old = CASES[manifest['case']]
                old_case = trial.CASES[old][0]
                expected = expectation[old_case]
                original = (trial.SUITE/'trials'/old/'raw.txt').read_text()
                row['previous_json_errors'] = baseline[old]['json_errors']
                previous_worker = baseline[old].get('worker', [])
                row['previous_worker_timing'] = previous_worker
                for image in manifest['images']:
                    path = escape(os.path.relpath(image['image'], SUITE), quote=True)
                    figures += (f'<figure><img src="{path}"><figcaption>{image["id"]} '
                                f'{escape(image["role"])}</figcaption></figure>')
                region = manifest['region']
                if region and manifest['case'] in ('target', 'references', 'boundary'):
                    x, y, right, bottom = region['bounds_half_open']
                    zoom = case/'review-zoom.png'
                    with Image.open(manifest['images'][0]['image']) as image:
                        image.crop((x-20, y-18, right+20, bottom+18)).save(zoom)
                    path = escape(os.path.relpath(zoom, SUITE), quote=True)
                    figures += f'<figure><img src="{path}"><figcaption>Target region zoom</figcaption></figure>'
            raw = ''.join(
                f'<details><summary>{stage} raw response</summary><pre>{escape((case/(stage+".txt")).read_text())}</pre></details>'
                for stage in ('evidence', 'reasoning', 'instructions') if (case/(stage+'.txt')).exists())
            timing = [event for event in batch.get('worker.jsonl', []) if event.get('case') == case.name]
            sections.append(f'<section><h2>{escape(folder.name+" / "+case.name)}</h2><div class="images">{figures}</div>'
                            f'<p>{escape(expected)}</p><div class="compare"><details><summary>Phase 6G.2 raw</summary>'
                            f'<pre>{escape(original)}</pre></details><details open><summary>Staged output and review</summary>'
                            f'<pre>{escape(json.dumps(row, indent=2, ensure_ascii=False))}</pre></details></div>'
                            f'{raw}<pre>{escape(json.dumps(timing, indent=2))}</pre></section>')
    (SUITE/'results.json').write_text(json.dumps(results, indent=2))
    output = SUITE/'review.html'
    output.write_text('<!doctype html><meta charset="utf-8"><title>Phase 6G.3 evidence review</title>'
                      '<style>body{font:15px system-ui;margin:2rem}section{border-top:1px solid #aaa}figure{margin:.4rem}'
                      '.images,.compare{display:flex;flex-wrap:wrap}img{width:180px}.compare details{width:min(100%,520px)}'
                      'pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>Phase 6G.3 evidence review</h1>'
                      '<a href="results.json">Structured results and full resource traces</a>'
                      '<h2>Batch resources</h2><table><thead><tr><th>Batch</th><th>RSS GiB</th><th>MLX GiB</th>'
                      '<th>Swap growth MiB</th><th>Wall seconds</th></tr></thead><tbody>'
                      + ''.join(hardware)+'</tbody></table>'+''.join(sections))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('worker', 'report', 'run'))
    parser.add_argument('batch', nargs='?')
    parser.add_argument('cases', nargs='*')
    parser.add_argument('--representation', choices=tuple(REPRESENTATIONS), default='E')
    parser.add_argument('--screen', action='store_true')
    parser.add_argument('--review', type=Path)
    parser.add_argument('--follow-on', action='store_true')
    args = parser.parse_args()
    if args.action == 'worker':
        worker(Path(args.batch))
    elif args.action == 'report':
        print(dashboard())
    else:
        run(args.batch, args.representation, args.cases, args.screen, args.review, args.follow_on)


if __name__ == '__main__':
    main()
