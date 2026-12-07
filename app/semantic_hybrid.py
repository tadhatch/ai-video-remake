"""Local hybrid visual evidence experiment with immutable benchmark inputs."""
import argparse
from fractions import Fraction
import fcntl
from html import escape
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import semantic_cv as vision, semantic_staged as staged, semantic_trial as trial


SUITE = trial.SUITE.parent/'phase6g4'
SAVED = {'moving': 'sailboat/references', 'boundary': 'boundary-focus/boundary',
         'sparse': 'motion/sparse', 'dense': 'motion/dense', 'unknown': 'controls/unknown',
         'cut': 'controls/cut'}
VISIBILITY = staged.record(object=staged.TEXT, appearance=staged.TEXT, geometry=staged.TEXT,
                           position=staged.TEXT, visible_edges=staged.TEXT,
                           visibility={'enum': ['visible', 'partly obscured', 'unknown']},
                           limitation=staged.TEXT)
JOINED = staged.record(object=staged.TEXT, evidence=staged.array(staged.TEXT, 3),
                       abstain={'type': 'boolean'}, limitation=staged.TEXT)


def load_png(row):
    path = Path(row['image'])
    if staged.digest(path) != row['image_sha256']:
        raise ValueError('Source fixture hash changed')
    with Image.open(path) as img:
        return np.array(img.convert('RGB'))


def mask_for(row, region, shape):
    mask = np.zeros(shape, bool)
    if region and row.get('mask') == region['mask'] and not row['crop']:
        x, y, right, bottom = region['bounds_half_open']
        mask[y:bottom, x:right] = True
    return mask


def extra_fixture(name, folder, base_region):
    from app.scaling_fixture import frame

    # These are reproducible control inputs made from the existing sailboat renderer.
    indices = (39, 40, 42)
    frozen, *_ = frame(40)
    rows = []
    for seq, index in enumerate(indices, 1):
        ref, _, mask, damaged = frame(index)
        if name == 'stationary':
            ref = frozen
            damaged = Image.composite(Image.new('RGB', ref.size, (29,29,29)), ref, mask)
        image = damaged if index == 40 else ref
        path = folder/f'F{seq:02}.png'
        image.save(path)
        rows.append({'id': f'F{seq:02}', 'image': str(path), 'index': index, 'pts': str(Fraction(index,12)),
                     'image_sha256': staged.digest(path), 'source_sha256': staged.sha256(image.tobytes()).hexdigest(),
                     'role': 'damaged target' if index == 40 else 'clean reference', 'scene': 'scene-1',
                     'mask': 'M01' if index == 40 else None, 'crop': None})
    return {'case': name, 'images': rows, 'region': base_region}


def analyze(name, manifest, folder):
    begin = time.monotonic()
    rows = sorted((row for row in manifest['images'] if row['crop'] is None and row['id'] != 'M01'),
                  key=lambda row: Fraction(row['pts']))
    images = {row['id']: load_png(row) for row in rows}
    masks = {row['id']: mask_for(row, manifest['region'], images[row['id']].shape[:2]) for row in rows}
    clean = [row for row in rows if not masks[row['id']].any()]
    pairs = []
    for left, right in zip(rows, rows[1:]):
        a, b = left['id'], right['id']
        data = vision.motion(images[a], images[b], masks[a], masks[b],
                             Fraction(right['pts'])-Fraction(left['pts']), left['scene']==right['scene'])
        pairs.append({'from': a, 'to': b, **data})
    clean_motion = None
    if len(clean) >= 2:
        left, right = clean[0], clean[-1]
        a, b = left['id'], right['id']
        clean_motion = vision.motion(images[a], images[b], masks[a], masks[b],
                                     Fraction(right['pts'])-Fraction(left['pts']), left['scene']==right['scene'])
        clean_motion.update(source=[a,b])
    target = next((row for row in rows if masks[row['id']].any()), rows[0])
    tid = target['id']
    edges, edge_image = vision.edge_cues(images[tid], masks[tid])
    refs = {}
    foreground = clean_motion and clean_motion['foreground']
    for ref in rows:
        rid = ref['id']
        if rid == tid:
            continue
        dx = dy = None
        if foreground and rid in {row['id'] for row in clean}:
            dt = float(Fraction(target['pts'])-Fraction(ref['pts']))
            ratio = dt/clean_motion['elapsed_seconds']
            dx, dy = foreground['dx']*ratio, foreground['dy']*ratio
        refs[rid] = vision.correspondence(images[tid], images[rid], masks[tid], masks[rid],
                                         dx, dy, ref['scene']==target['scene'])
    preview = Image.fromarray(images[tid])
    draw = ImageDraw.Draw(preview)
    ys, xs = np.where(edge_image)
    for x,y in zip(xs.tolist(), ys.tolist()):
        draw.point((x,y), fill='#ffc547')
    if foreground:
        a, b = foreground['from_xy'], foreground['to_xy']
        draw.line((tuple(a),tuple(b)), fill='#52edff', width=2)
        draw.ellipse((b[0]-3,b[1]-3,b[0]+3,b[1]+3), fill='#52edff')
    if manifest['region']:
        x,y,right,bottom = manifest['region']['bounds_half_open']
        draw.rectangle((x-1,y-1,right,bottom), outline='#f578af')
    preview.save(folder/'evidence-preview.png')
    return {'case': name, 'origin': 'conventional CV', 'target': tid, 'pairs': pairs, 'clean_motion': clean_motion,
            'reference_candidates': refs, 'edges': edges, 'cpu_seconds': time.monotonic()-begin,
            'validation': 'measured heuristic cues; require reviewer acceptance'}


def prepare():
    SUITE.mkdir(parents=True, exist_ok=True)
    folder = SUITE/'inputs'
    folder.mkdir()
    base = staged.read(staged.SUITE/SAVED['moving']/'manifest.json')['region']
    for name in (*SAVED, 'stationary', 'intermittent'):
        case = folder/name
        case.mkdir()
        manifest = (staged.read(staged.SUITE/SAVED[name]/'manifest.json') if name in SAVED
                    else extra_fixture(name, case, base))
        if name == 'moving':
            mask = trial.SUITE/'inputs/f-boundary/01-mask.png'
            if staged.digest(mask) != base['mask_sha256']:
                raise ValueError('Authoritative mask hash differs from saved region')
            with Image.open(mask) as original:
                if list(original.getbbox()) != base['bounds_half_open'] or sum(original.histogram()[1:255]):
                    raise ValueError('Fixture mask is not the expected solid rectangular region')
        staged.write(case/'manifest.json', manifest)
        staged.write(case/'cv.json', analyze(name, manifest, case))


def selected_images():
    moving = staged.read(SUITE/'inputs/moving/manifest.json')['images']
    unknown = staged.read(SUITE/'inputs/unknown/manifest.json')['images'][0]
    cut = staged.read(SUITE/'inputs/cut/manifest.json')['images']
    return ([{'key': f"moving-{row['id']}", **row} for row in moving]
            + [{'key': 'unknown-F01', **unknown}, *[{'key': f"cut-{row['id']}", **row} for row in (cut[0], cut[-1])]])


def worker(directory):
    from mlx_vlm import load

    request = staged.read(directory/'request.json')
    begin = time.monotonic()
    model, processor = load(str(trial.MODEL))
    print(json.dumps({'load_seconds': time.monotonic()-begin}), flush=True)
    with (directory/'raw.txt').open('x') as summary:
        for job in request['jobs']:
            name = job['key']
            folder = directory/name
            folder.mkdir()
            if request['mode'] == 'observe':
                load_png(job)
                known = (' If a solid missing-data patch is present, treat the marked dark pixels as excluded '
                         'data, not a real object, material, or color. Describe only the visible parts.'
                         if job.get('mask') else '')
                prompt = ('Describe the most salient visible object in this single image. Use short phrases for '
                          'object, color or texture, geometry, relative position, and actually visible edge directions. '
                          'Give a limitation where content cannot be seen. Never reconstruct hidden content.'+known)
                schema, images = VISIBILITY, [job['image']]
            else:
                prompt = ('Select only evidence IDs that support a semantic object identification in the target. '
                          'Do not infer geometry, color, motion or missing pixels. If observations disagree or are '
                          'insufficient, abstain. Do not mention the missing-data patch as an object. '
                          +json.dumps(job['evidence'], ensure_ascii=False))
                schema, images = JOINED, []
            staged.write(folder/'prompt.json', {'prompt': prompt, 'images': images})
            parsed, errors = staged.infer(model, processor, prompt, images, schema, folder/'response.txt', request['mode'])
            if request['mode'] == 'join' and not errors:
                if len(set(parsed['evidence'])) != len(parsed['evidence']) or any(
                        key not in job['evidence'] for key in parsed['evidence']):
                    errors.append('Unknown or duplicate evidence ID')
            status = 'invalid structured response' if errors else 'human review required'
            staged.write(folder/'result.json', {'origin': 'VLM', 'source': job, 'result': parsed,
                                               'errors': errors, 'status': status})
            summary.write(f'{name} {status}\n')
            summary.flush()


def run(batch, mode, jobs, follow=False):
    with (trial.SUITE/'trials/lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trial.verify_checkpoint()
        folder = SUITE/batch
        folder.mkdir()
        initial = trial.preflight(folder/'baseline.jsonl', follow_on=follow)
        trial.supervise(folder, {'mode': mode, 'jobs': jobs, 'revision': trial.REVISION,
                                 'temperature': 0}, initial, worker_script=Path(__file__).resolve())


def compose(cv, accepted, joined=None):
    """Use only explicitly reviewed semantic IDs and valid measured candidates."""
    review = {row['id']: row for row in accepted if row['disposition'] == 'accepted'}
    if joined is not None:
        if (joined['abstain'] or not set(joined['evidence']) <= set(review)
                or any(review[key]['object'] != joined['object'] for key in joined['evidence'])):
            return None
        review = {key: review[key] for key in joined['evidence']}
    eligible = [row for row in review.values()
                if cv['reference_candidates'].get(row['frame'], {}).get('usable')]
    if not eligible or not cv['edges']['segments'] or len({row['object'] for row in eligible}) != 1:
        return None
    scope = [staged.POLICY, 'Leave uncertain geometry, exact texture, and hidden joins unspecified.']
    motion_data = (cv['clean_motion'] or {}).get('foreground')
    foreground = [f"Use the same-scene reference silhouette of the {eligible[0]['object']} as a local guide.",
                  'Continue only the visible sail edges through the masked intersection where alignment supports them.']
    if motion_data and motion_data['direction'] in {'right', 'left'}:
        foreground.append(f"Maintain measured {motion_data['direction']}ward foreground motion relative to the background.")
    background = ['Continue surrounding water texture outside the projected object boundary within the mask.']
    return {'status': 'candidate for human review', 'measurement': cv['case'],
            'semantic_ids': [row['id'] for row in eligible],
            'reference_ids': [row['frame'] for row in eligible],
            'measured_evidence_ids': [f"{cv['case']}:edges", f"{cv['case']}:clean_motion",
                                      *(f"{cv['case']}:reference:{row['frame']}" for row in eligible)],
            'positive': ' '.join(scope+foreground+background), 'negative': staged.NEGATIVE,
            'limitations': ['Partial silhouette and template translation only',
                            'No assumption about exact hidden joins or texture placement']}


def observations():
    rows = {}
    for batch in ('observe-moving', 'observe-controls', 'join'):
        for path in sorted((SUITE/batch).glob('*/result.json')):
            item = staged.read(path)
            item['raw_response'] = (path.parent/'response.txt').read_text()
            rows[path.parent.name] = item
    return rows


def make_join_request():
    review = staged.read(SUITE/'review.json')
    selected = review['semantic_acceptance']
    verified = {}
    for row in selected:
        result = observations()[row['id']]
        if (row['disposition'] != 'accepted' or result['errors']
                or result['source']['id'] != row['frame']):
            continue
        verified[row['id']] = {'object': row['object'], 'scope': 'accepted visible clean-reference identity only'}
    staged.write(SUITE/'join-requests.json', [{'key': 'moving-joined', 'evidence': verified},
                                             {'key': 'unknown-joined', 'evidence': {}}])


def contour_preview(case, manifest, cv):
    row = next(row for row in manifest['images'] if row['id'] == cv['target'])
    pixels = load_png(row)
    invalid = mask_for(row, manifest['region'], pixels.shape[:2])
    _, support = vision.warm_component(pixels, invalid)
    contours, _ = cv2.findContours(support.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    preview = pixels.copy()
    cv2.drawContours(preview, contours, -1, (73, 243, 167), 1)
    Image.fromarray(preview).save(case/'foreground-contours.png')
    return len(contours)


def report():
    items = observations()
    review_path = SUITE/'review.json'
    review = staged.read(review_path) if review_path.exists() else {}
    evidence = {}
    sections = []
    for case in sorted((SUITE/'inputs').iterdir()):
        manifest = staged.read(case/'manifest.json')
        cv = staged.read(case/'cv.json')
        count = contour_preview(case, manifest, cv)
        rows = {row['id']: row for row in manifest['images']}
        target_row = rows[cv['target']]
        target = load_png(target_row)
        target_mask = mask_for(target_row, manifest['region'], target.shape[:2])
        feature_results = {}
        if target_mask.any():
            for key, alignment in cv['reference_candidates'].items():
                if alignment['state'] == 'rejected scene':
                    continue
                reference = load_png(rows[key])
                feature_results[key] = vision.local_features(
                    target, reference, target_mask, mask_for(rows[key], manifest['region'], reference.shape[:2]),
                    alignment.get('dx'), alignment.get('dy'))
        evidence[case.name] = {'metadata': manifest, 'measured': cv,
                               'foreground_proxy_contour_count': count, 'local_feature_checks': feature_results,
                               'review_expectation': review.get('cases',{}).get(case.name)}
        figures = ''.join(f'<figure><img src="{escape(os.path.relpath(row["image"], SUITE), quote=True)}">'
                          f'<figcaption>{row["id"]} {escape(row["role"])} · {row["index"]} · {row["pts"]} s</figcaption></figure>'
                          for row in manifest['images'])
        figures += (f'<figure><img src="inputs/{case.name}/evidence-preview.png"><figcaption>Motion and edges</figcaption></figure>'
                    f'<figure><img src="inputs/{case.name}/foreground-contours.png"><figcaption>Palette contours</figcaption></figure>')
        summary = {'expectation and review': evidence[case.name]['review_expectation'],
                   'motion': cv['clean_motion'], 'reference_candidates': cv['reference_candidates'],
                   'keypoint correspondence': feature_results,
                   'edge_segments': cv['edges']['segments'], 'cpu_seconds': cv['cpu_seconds']}
        sections.append(f'<section><h2>{case.name}</h2><div class="figures">{figures}</div>'
                        f'<details><summary>Measurements and review</summary><pre>{escape(json.dumps(summary, indent=2))}</pre></details></section>')
    comparisons = {'cv-only': {'status': 'generic review baseline', 'positive': staged.POLICY +
                               ' Maintain measured rightward foreground motion. Use visible boundary cues while leaving '
                               'hidden object attributes unspecified.',
                               'measurement': 'moving:clean_motion'}}
    joined = items.get('moving-joined', {})
    if review.get('semantic_acceptance'):
        cv = evidence['moving']['measured']
        selected = review['semantic_acceptance']
        comparisons['hybrid-deterministic'] = compose(cv, selected)
        comparisons['hybrid-joined'] = compose(cv, selected, joined['result']) if joined and not joined['errors'] else None
    old_case = staged.SUITE/'sailboat/references/result.json'
    comparisons['prior-vlm-only'] = staged.read(old_case)
    previous = staged.read(trial.SUITE/'live-results.json')
    comparisons['phase6g2-matched-baseline'] = {name: previous['trials'][name]['json_errors']
                                              for name in ('b-both','c-sparse','c-dense','d-cut')}
    control = staged.SUITE/'instruction-control/references/deterministic.json'
    comparisons['prior-human-authored-control'] = staged.read(control) if control.exists() else None
    measurements = {}
    for label in ('observe-moving','observe-controls','join'):
        folder = SUITE/label
        if (folder/'status.json').exists():
            outcome = staged.read(folder/'status.json')
            for filename in ('worker.jsonl','resources.jsonl','baseline.jsonl','recovery.jsonl'):
                path = folder/filename
                if path.exists():
                    lines = path.read_text().splitlines()
                    outcome[filename] = [json.loads(line) for line in lines if line.startswith('{') and line.endswith('}')]
            measurements[label] = outcome
    artifact = {'evidence': evidence, 'semantic': items, 'comparisons': comparisons,
                'review': review, 'measurements': measurements}
    (SUITE/'results.json').write_text(json.dumps(artifact, indent=2))
    observations_html = ''.join(
        f'<section><h3>{escape(key)}</h3><pre>{escape(json.dumps(item, indent=2, ensure_ascii=False))}</pre></section>'
        for key, item in items.items())
    summary = {}
    for name, batch in measurements.items():
        samples = batch.get('resources.jsonl', [])
        summary[name] = {'status': batch['status'], 'wall_seconds': batch['wall_seconds'],
                         'rss_peak': max((row['rss_bytes'] for row in samples), default=None),
                         'mlx_peak': max((row.get('mlx_peak_bytes', 0) for row in batch.get('worker.jsonl', [])), default=None),
                         'sampled_swap': sorted({row['swap_bytes'] for row in samples}),
                         'recovery_samples': len(batch.get('recovery.jsonl', []))}
    html = SUITE/'review.html'
    html.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Phase 6G.4 hybrid evidence</title>'
                    '<style>body{font:15px system-ui;margin:2rem;color:#243244}figure{margin:.4rem}'
                    '.figures{display:flex;flex-wrap:wrap}img{width:235px}pre{white-space:pre-wrap;overflow-wrap:anywhere}'
                    'section{border-top:1px solid #aaa}figcaption{max-width:235px}</style>'
                    '<h1>Phase 6G.4 hybrid evidence</h1><a href="results.json">Results and resource traces</a>'
                    '<p>Cyan shows measured centroid displacement. Gold shows boundary edges. Green shows palette contours. '
                    'These overlays are reviewer aids.</p>'+''.join(sections)+
                    '<h2>Independent and joined observations</h2>'+observations_html+
                    f'<h2>Candidate comparisons</h2><pre>{escape(json.dumps(comparisons,indent=2))}</pre>'
                    f'<h2>Resource summary</h2><pre>{escape(json.dumps(summary,indent=2))}</pre></html>')
    return html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('worker','prepare','observe','join-ready','join','report'))
    parser.add_argument('argument', nargs='?')
    args = parser.parse_args()
    if args.action == 'worker':
        worker(Path(args.argument))
    elif args.action == 'prepare':
        prepare()
    elif args.action == 'observe':
        jobs = selected_images()
        run('observe-moving', 'observe', jobs[:4])
        run('observe-controls', 'observe', jobs[4:], follow=True)
    elif args.action == 'join-ready':
        make_join_request()
    elif args.action == 'join':
        run('join', 'join', staged.read(SUITE/'join-requests.json'), follow=True)
    else:
        print(report())


if __name__ == '__main__':
    main()
