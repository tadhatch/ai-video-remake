"""Operate the long-video simulator or explicitly approved pc-video CUDA transport."""
import argparse
from html import escape
import os
from io import BytesIO
from pathlib import Path

import httpx
import numpy as np
from PIL import Image, ImageChops

from .long_video_execution import Execution, FAULTS, read
from .long_video_live import LiveExecution
from .masks import read_source, validate_mask
from .video_media import digest

from .long_video_cli import dump, report as planning_report
from .video_assembly import read_receipt
from .video_manifest import Manifest, atomic_bytes


def execution_report(execution, truth=None):
    ledger = execution.status()
    candidates = execution.candidates()
    plan_report = planning_report(execution.path, execution.stored)
    root = execution.root
    live = execution.mode == 'live-cuda'
    truth_paths = {}
    if truth:
        truth_paths = {frame['index']: truth / f'{frame["frame_id"]}.png' for frame in execution.plan['frames']}
        for frame in execution.plan['frames']:
            picture = read_source(truth_paths[frame['index']].read_bytes())
            if picture.size != (frame['width'], frame['height']):
                raise ValueError('Ground truth PNG dimensions differ from the source')

    def link(path, label):
        return f'<a href="{escape(os.path.relpath(path, root))}">{escape(label)}</a>'

    with Manifest.open(execution.video, readonly=True) as manifest:
        master = read_receipt(manifest, f'{execution.assembly_prefix}-{execution.plan_hash[:24]}-master')
        preview = read_receipt(manifest, f'{execution.assembly_prefix}-{execution.plan_hash[:24]}-comparison')
    media = ''
    timeline = ''
    if master:
        verification = master['verification']
        ticks = verification['pts_ticks']
        base = verification['time_base']
        media = f'<p>{link(master["output"], "Verified lossless master")}</p>'
        timeline = ''.join(f'<tr><td>{row["source_index"]}</td><td>{row["source_pts"]}</td>'
                           f'<td>{row["presentation_hold"]}</td><td>{tick} × {base}</td><td>{row["owner"]}</td></tr>'
                           for row, tick in zip(execution.plan['output_ownership'], ticks))
        media += f'<pre>{escape(dump(verification))}</pre>'
    if preview:
        path = escape(os.path.relpath(preview['output'], root))
        media = (f'<video controls preload="metadata" src="{path}"></video>' +
                 ('<p>Original damaged source on the left and repair on the right.</p>' if live else
                  '<p>Original damaged source on the left and simulated repair on the right.</p>')) + media
    overlaps = []
    for item in execution.plan['output_ownership']:
        options = item['repair_candidates']
        if len(options) < 2:
            continue
        index = str(item['source_index'])
        entries = []
        for window in options:
            candidate = candidates.get(window, {}).get(index)
            if candidate:
                url = escape(os.path.relpath(candidate['path'], root))
                entries.append(f'<figure><a href="{url}"><img src="{url}" alt="{window} candidate"></a>'
                               f'<figcaption>{window} · slot {candidate["slot"]}</figcaption></figure>')
            else:
                entries.append(f'<p>{window} candidate unavailable</p>')
        available = [candidates[w][index]['path'] for w in options if index in candidates.get(w, {})]
        if live and len(available) >= 2:
            frame = execution.plan['frames'][int(index)]
            size = frame['width'], frame['height']
            mask = validate_mask(execution.video / frame['mask_path'], size)
            x0, y0, x1, y1 = mask.getbbox()
            box = max(0, x0-12), max(0, y0-12), min(size[0], x1+12), min(size[1], y1+12)
            def crop(path):
                return read_source(Path(path).read_bytes()).crop(box)

            native_crops = [crop(path) for path in available]
            views = [('Damaged source', crop(execution.video / frame['frame_path']))]
            if frame['index'] in truth_paths:
                reference = truth_paths[frame['index']]
                views.append((f'Ground truth · SHA-256 {digest(reference)[:12]}', crop(reference)))
            views.extend((f'Candidate {i + 1}', picture) for i, picture in enumerate(native_crops))
            views.extend((f'Candidate {i + 1} vs 1 · RGB absolute difference ×4',
                          ImageChops.difference(native_crops[0], picture).point(lambda value: min(255, value * 4)))
                         for i, picture in enumerate(native_crops[1:], 1))
            for i, (label, picture) in enumerate(views):
                url = f'overlap-{int(index):06d}-{i:02d}.png'
                scaled = picture.resize((picture.width * 3, picture.height * 3), Image.Resampling.NEAREST)
                target = root / url
                if target.exists():
                    with Image.open(target) as prior:
                        if prior.tobytes() != scaled.tobytes():
                            raise ValueError('Existing review image differs. Use the original ground truth selection.')
                else:
                    payload = BytesIO()
                    scaled.save(payload, format='PNG')
                    atomic_bytes(target, payload.getvalue())
                entries.append(f'<figure><img src="{url}" alt="{escape(label)}"><figcaption>'
                               f'{escape(label)}</figcaption></figure>')
        overlaps.append(f'<h3>Frame {index} · designated owner {item["owner"]}</h3>'
                        f'<div class="alternates">{"".join(entries)}</div>')
    window_details = []
    for window in execution.plan['windows']:
        wid = window['id']
        state = ledger['windows'][wid]
        details = []
        for folder, attempt in execution.attempts(wid):
            caption = f'Attempt {attempt["attempt_number"]} · {attempt["status"]}'
            details.append(f'<p>{link(folder / "job.json", caption)} · {escape(str(attempt.get("error") or ""))}</p>')
            if live and attempt.get('native_job'):
                job = Path(attempt['native_job'])
                available = [name for name in ('job.json', 'resource-summary.json', 'resources.json', 'history.json')
                             if (job / name).is_file()]
                details.append('<p>' + ' · '.join(link(job / name, name) for name in available) + '</p>')
                if attempt['status'] == 'completed' and (job / 'generated.mp4').is_file():
                    url = escape(os.path.relpath(job / 'generated.mp4', root))
                    details.append(f'<video controls preload="metadata" src="{url}"></video>')
                    native = read(job / 'job.json')
                    timings = {'carrier_staging_seconds': attempt.get('input_staging_seconds'),
                               'native_staging_seconds': native.get('native_input_staging_seconds'),
                               'backend_execution_seconds': native.get('execution_seconds'),
                               'node_observations': native.get('node_wall_seconds'),
                               'node_timing_status': native.get('node_timing'),
                               'native_validation_seconds': native.get('native_output_validation_and_publication_seconds'),
                               'candidate_validation_seconds': attempt.get('validation_seconds')}
                    details.append(f'<pre>{escape(dump(timings))}</pre>')
        window_details.append(f'<details><summary>{wid} · {state["status"]} · {window["padding_frames"]} '
                              f'padded slots</summary>{"".join(details)}'
                              f'<pre>{escape(dump(window["model_slots"]))}</pre></details>')
    selected = root / 'selected-frames.json'
    if selected.is_file():
        media += f'<p>{link(selected, "Published frame inventory")}</p>'
    original = execution.plan['source']['source']
    media = f'<p>{link(original, "Original source video")}</p>' + media
    transitions = ''
    if live and master:
        final = execution.final_frames()
        boundary = [i for i in range(1, len(final)) if final[i]['owner'] != final[i-1]['owner']]
        indices = sorted({j for i in boundary for j in range(max(1, i-2), min(len(final), i+3))})
        residuals = []
        for i in indices:
            previous, following = execution.plan['frames'][i-1:i+1]
            size = following['width'], following['height']
            union = np.asarray(validate_mask(execution.video / previous['mask_path'], size)) > 0
            union |= np.asarray(validate_mask(execution.video / following['mask_path'], size)) > 0
            if not union.any():
                continue
            def pixels(path):
                return np.asarray(read_source(Path(path).read_bytes()), dtype=np.int16)
            before = truth_paths.get(i-1, execution.video / previous['frame_path'])
            after = truth_paths.get(i, execution.video / following['frame_path'])
            residual = (pixels(final[i]['path']) - pixels(final[i-1]['path'])) - (pixels(after) - pixels(before))
            residuals.append({'transition_into_frame': i, 'mean_absolute_rgb_delta_residual': float(
                np.abs(residual[union]).mean()), 'baseline': 'truth' if truth_paths else 'damaged source'})
        transitions = f'<h2>Temporal residuals near ownership changes</h2><pre>{escape(dump(residuals))}</pre>'
    output = root / 'review.html'
    title = 'Native multi-window execution' if live else 'Simulated multi-window execution'
    description = 'Local CUDA transport receipts' if live else 'CPU-authored candidates with no model inference'
    content = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>body{{font:16px system-ui;color:#242426;background:#faf9f5;max-width:75rem;margin:2rem auto;padding:0 1rem}}
td,th{{padding:.35rem;text-align:left;border-bottom:1px solid #ddd}} video{{width:min(100%,65rem)}}
img{{max-width:100%;max-height:16rem}} .alternates{{display:flex;gap:1rem}} figure{{margin:0}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere}} details{{padding:.4rem}}</style>
<h1>{title}</h1>
<p>{description}. Plan {execution.plan_hash}.</p>
<p>{link(plan_report, 'Original plan timeline')}</p>
<h2>Synchronized comparison and verification</h2>{media}
<h2>Window states, attempts and input slots</h2>{''.join(window_details)}
<h2>Competing damaged-overlap candidates</h2>{''.join(overlaps)}
{transitions}<h2>Original timestamps and assembled timeline</h2>
<table><tr><th>Source frame</th><th>Original PTS (s)</th><th>Original hold (s)</th>
<th>Assembled PTS (mux time base)</th><th>Owner</th></tr>{timeline}</table>"""
    atomic_bytes(output, content.encode())
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--live', action='store_true', help='Use the separate pc-video CUDA execution ledger')
    parser.add_argument('--models', type=Path, help='Existing checkpoint directory for live commands')
    parser.add_argument('plan', type=Path)
    from .long_video_correction import MODES, correct

    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('init', 'status', 'window', 'run', 'resume', 'retry', 'validate', 'candidates',
                 'select', 'assemble', 'report', 'correct'):
        command = commands.add_parser(name)
        if name in ('run', 'resume', 'retry'):
            command.add_argument('--approve-live', action='store_true')
        if name == 'correct':
            command.add_argument('--mode', choices=MODES, default='raw')
            command.add_argument('--selection-sha256', required=True)
            command.add_argument('--output', type=Path, required=True)
            command.add_argument('--truth', type=Path)
        if name == 'report':
            command.add_argument('--truth', type=Path)
        if name in ('init', 'retry'):
            command.add_argument('--approve', action='store_true', required=True)
        if name == 'init':
            command.add_argument('--reference', nargs=2, action='append', default=[], metavar=('WINDOW', 'FRAME'))
        if name in ('run', 'retry', 'window'):
            command.add_argument('--window', required=name != 'run')
        if name == 'run':
            command.add_argument('--limit', type=int, default=1)
            command.add_argument('--simulate-fault', choices=FAULTS)
        if name == 'select':
            command.add_argument('--publish', action='store_true', help='Persist the verified final frame inventory')
        if name == 'assemble':
            command.add_argument('--comparison', action='store_true')
    args = parser.parse_args(argv)
    try:
        execution = LiveExecution(args.plan, args.config, args.models) if args.live else Execution(
            args.plan, args.config)
        live_approval = {'approve_live': args.approve_live} if args.live and args.command in (
            'run', 'resume', 'retry') else {}
        match args.command:
            case 'init':
                references = {window: int(frame) for window, frame in args.reference}
                if len(references) != len(args.reference):
                    raise ValueError('Choose at most one reference per window')
                result = execution.initialize(references)
            case 'status':
                result = execution.status()
            case 'window':
                result = execution.status()['windows'][args.window]
            case 'run':
                result = execution.advance(args.window, limit=args.limit, fault=args.simulate_fault, **live_approval)
            case 'resume':
                result = execution.advance(resume=True, **live_approval)
            case 'retry':
                result = execution.advance(args.window, retry=True, **live_approval)
            case 'validate' | 'candidates':
                result = execution.candidates()
            case 'select':
                result = execution.publish_selection() if args.publish else execution.final_frames()
            case 'assemble':
                result = execution.assemble(args.comparison)
            case 'correct':
                result = correct(execution, args.output, args.selection_sha256, args.mode, args.truth)
            case 'report':
                result = {'report': str(execution_report(execution, args.truth))}
        print(dump(result))
        if args.live and args.command in ('run', 'resume', 'retry') and any(
                item['status'] not in ('completed', 'skipped') for item in result):
            parser.exit(3, 'Window requires review before further live work.\n')
    except (OSError, RuntimeError, ValueError, KeyError, httpx.HTTPError) as error:
        parser.exit(2, f'Long-video execution: {error}\n')


if __name__ == '__main__':
    main()
