"""Build ordinary-damage controls and register their simulated repairs without inference."""
import hashlib
import json
from pathlib import Path
import runpy
import shutil
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.jobs import write_yaml
from app.masks import load_provider
from app.video_manifest import Manifest, atomic_bytes, create_manifest
from app.video_media import digest
from app.video_temporal import decode_rgb
from app.video_repair import approval, attach_job, finish_attempt, row_at, start_attempt, validate_repaired
from app.video_work import analyze, extract

EVENTS = {2: 'temporary damage during camera pan', 5: 'damage over moving object', 7: 'one-sided occlusion',
          9: 'persistent damage begins', 10: 'persistent damage', 11: 'persistent damage ends',
          13: 'damage on scene boundary', 15: 'damage during natural lighting change'}


def make_fixture(directory):
    encode = runpy.run_path(str(Path(__file__).with_name('temporal-acceptance.py')))['encode']
    receipt = directory/'control.json'
    if receipt.exists():
        return receipt
    folders = {name: directory/name for name in ('original', 'candidate', 'truth', 'masks')}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(706)
    grains = cv2.GaussianBlur(rng.normal(0, 30, (120, 236, 3)).astype(np.float32), (3, 3), .6)
    yy, xx = np.indices(grains.shape[:2])
    texture = (np.sin(xx/4.8)*16 + np.sin(yy/2.7)*12)[..., None] + grains
    events = {}
    for index in range(18):
        color = (73, 128, 164) if index < 13 else (173, 108, 59)
        shifted = texture[:, index*2:index*2+192]
        light = index*1.2 + max(0, index-14)*4.
        clean = Image.fromarray(np.rint(np.clip(shifted+color+light, 0, 255)).astype(np.uint8))
        draw = ImageDraw.Draw(clean)
        position = 33+index*3
        draw.rectangle((position-11, 37, position+11, 63), fill='#96bb6e', outline='#d5deeb', width=2)
        draw.line((position-8, 46, position+8, 46), fill='#356d7d', width=3)
        if index == 6:
            draw.rectangle((111, 68, 135, 105), fill='#f0bc31')
        approved = Image.new('L', clean.size)
        source = clean.copy()
        if index in EVENTS:
            centers = {5: (48, 49), 7: (123, 87)}
            cx, cy = centers.get(index, (122, 37 if index in (2, 15) else 81))
            ImageDraw.Draw(approved).ellipse((cx-9, cy-8, cx+9, cy+8), fill=255)
            source.paste((17, 19, 21), mask=approved)
        estimate = source.copy()
        if index in EVENTS:
            estimate.paste((147, 77, 132), mask=approved)
        filename = f'frame-{index:09d}.png'
        for key, image in [('original', source), ('candidate', estimate), ('truth', clean), ('masks', approved)]:
            image.save(folders[key]/filename)
        events[filename] = {key: digest(folders[key]/filename) for key in folders}
    for role, name, preview in [('original', 'original.mkv', False), ('candidate', 'candidate.mkv', False),
                                ('truth', 'truth-preview.mp4', True)]:
        if not (directory/name).exists():
            encode(folders[role], 10, directory/name, preview)
    atomic_bytes(receipt, json.dumps({'kind': 'simulated temporal defects', 'original': 'original.mkv',
        'original_sha256': digest(directory/'original.mkv'), 'candidate': 'candidate.mkv',
        'candidate_sha256': digest(directory/'candidate.mkv'), 'masks': 'masks', 'truth_frames': 'truth',
        'truth_preview': 'truth-preview.mp4', 'injected_events': EVENTS, 'simulated_repairs': sorted(EVENTS),
        'frame_hashes': events, 'inference_requests': 0}, indent=2).encode())
    return receipt


def register_simulated(project, directory, receipt_path, config):
    receipt = json.loads(receipt_path.read_text())
    root = receipt_path.parent
    source = root/receipt['original']
    candidate = root/receipt['candidate']
    if digest(source) != receipt['original_sha256'] or digest(candidate) != receipt['candidate_sha256']:
        raise ValueError('Synthetic control video identity changed')
    if not (directory/'manifest.sqlite3').exists():
        create_manifest(directory, source)
    with Manifest.open(directory) as manifest, manifest.writer():
        pinned, stamp = manifest.verify_source()
        if pinned != source:
            raise ValueError('Synthetic control manifest refers to another fixture')
        if not manifest.setting('last_repair'):
            extract(manifest, pinned, stamp, {'kind': 'all'})
            analyze(manifest, {'kind': 'all'}, load_provider(None, config), root/receipt['masks'],
                    project.parent, 'bypass', False)
        rows = list(manifest.rows())
        size = (rows[0]['width'], rows[0]['height'])
        for pixels, row in zip(decode_rgb(candidate, 0, size, len(rows)), rows):
            filename = row['frame_id']+'.png'
            with Image.open(root/'candidate'/filename) as png:
                if not np.array_equal(np.asarray(png.convert('RGB')), pixels):
                    raise ValueError('Simulated repair PNG disagrees with its lossless fixture')
            hashes = receipt['frame_hashes'].get(filename, receipt['frame_hashes'].get(row['frame_id']))
            if digest(root/receipt['masks']/filename) != hashes.get('mask', hashes.get('masks')):
                raise ValueError('Synthetic mask identity changed')
        indices = set(receipt['simulated_repairs'])
        provenance = {'type': 'synthetic simulated repair', 'inference_requests': 0,
                      'control_sha256': digest(receipt_path), 'candidate_sha256': receipt['candidate_sha256']}
        key = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
        spec = SimpleNamespace(key=key, settings=provenance)
        for row in rows:
            index = row['frame_index']
            if index not in indices:
                if row['repair_status'] != 'skipped':
                    raise ValueError('Fixture contains an unexpected approved mask')
                continue
            if row['repair_status'] == 'completed':
                if row['repair_key'] != key:
                    raise ValueError('Fixture repair identity changed')
                continue
            file = row['frame_id']+'.png'
            _, _, _, mask = approval(manifest, row).read(manifest.artifact(row['frame_path']))
            job_key = hashlib.sha256(f'{key}/{index}'.encode()).hexdigest()[:32]
            job = project/'inpainting'/job_key
            job.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root/'candidate'/file, job/'image-000.png')
            mask.save(job/'mask.png')
            write_yaml(job/'job.yaml', {'status': 'completed', 'outside_mask_verified': True,
                'input_frame': str(manifest.artifact(row['frame_path'])), 'input_sha256': row['frame_sha256'],
                'approved_snapshot_sha256': row['mask_sha256'], 'approval_identity': row['analysis_identity'],
                'mask': {'snapshot_sha256': digest(job/'mask.png')}, 'model': None, 'provenance': provenance})
            output = job/'image-000.png'
            checksum = validate_repaired(manifest, row, output)
            attempt = start_attempt(manifest, row, spec)
            attach_job(manifest, row, attempt, job)
            record = manifest.db.execute('SELECT * FROM repair_attempts WHERE id=?', (attempt,)).fetchone()
            finish_attempt(manifest, row_at(manifest, index), record, 'completed',
                           output=str(output.relative_to(project)), sha=checksum, requests=0)
        manifest.set_setting('last_repair', {'key': key, 'settings': provenance})
