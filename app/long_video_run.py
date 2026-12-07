"""Operate the Phase 7B.1 simulator. This CLI has no live backend transport."""
import argparse
from html import escape
import os
from pathlib import Path

from .long_video_cli import dump, report as planning_report
from .long_video_execution import Execution, FAULTS
from .video_assembly import read_receipt
from .video_manifest import Manifest, atomic_bytes


def execution_report(execution):
    ledger = execution.status()
    candidates = execution.candidates()
    plan_report = planning_report(execution.path, execution.stored)
    root = execution.root

    def link(path, label):
        return f'<a href="{escape(os.path.relpath(path, root))}">{escape(label)}</a>'

    with Manifest.open(execution.video, readonly=True) as manifest:
        master = read_receipt(manifest, f'7b1-{execution.plan_hash[:24]}-master')
        preview = read_receipt(manifest, f'7b1-{execution.plan_hash[:24]}-comparison')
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
        media = (f'<video controls preload="metadata" src="{path}"></video>'
                 '<p>Original damaged source on the left and simulated repair on the right.</p>') + media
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
        window_details.append(f'<details><summary>{wid} · {state["status"]} · {window["padding_frames"]} '
                              f'padded slots</summary>{"".join(details)}'
                              f'<pre>{escape(dump(window["model_slots"]))}</pre></details>')
    output = root / 'review.html'
    content = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Phase 7B.1 simulation</title>
<style>body{{font:16px system-ui;color:#242426;background:#faf9f5;max-width:75rem;margin:2rem auto;padding:0 1rem}}
td,th{{padding:.35rem;text-align:left;border-bottom:1px solid #ddd}} video{{width:min(100%,65rem)}}
img{{max-width:100%;max-height:16rem}} .alternates{{display:flex;gap:1rem}} figure{{margin:0}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere}} details{{padding:.4rem}}</style>
<h1>Simulated multi-window execution</h1>
<p>CPU-authored candidates with no model inference. Plan {execution.plan_hash}.</p>
<p>{link(plan_report, 'Original plan timeline')}</p>
<h2>Synchronized comparison and verification</h2>{media}
<h2>Window states, attempts and input slots</h2>{''.join(window_details)}
<h2>Competing damaged-overlap candidates</h2>{''.join(overlaps)}
<h2>Original timestamps and assembled timeline</h2>
<table><tr><th>Source frame</th><th>Original PTS (s)</th><th>Original hold (s)</th>
<th>Assembled PTS (mux time base)</th><th>Owner</th></tr>{timeline}</table>"""
    atomic_bytes(output, content.encode())
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('plan', type=Path)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('init', 'status', 'window', 'run', 'resume', 'retry', 'validate', 'candidates',
                 'select', 'assemble', 'report'):
        command = commands.add_parser(name)
        if name in ('init', 'retry'):
            command.add_argument('--approve', action='store_true', required=True)
        if name == 'init':
            command.add_argument('--reference', nargs=2, action='append', default=[], metavar=('WINDOW', 'FRAME'))
        if name in ('run', 'retry', 'window'):
            command.add_argument('--window', required=name != 'run')
        if name == 'run':
            command.add_argument('--limit', type=int, default=1)
            command.add_argument('--simulate-fault', choices=FAULTS)
        if name == 'assemble':
            command.add_argument('--comparison', action='store_true')
    args = parser.parse_args(argv)
    try:
        execution = Execution(args.plan, args.config)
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
                result = execution.advance(args.window, limit=args.limit, fault=args.simulate_fault)
            case 'resume':
                result = execution.advance(resume=True)
            case 'retry':
                result = execution.advance(args.window, retry=True)
            case 'validate' | 'candidates':
                result = execution.candidates()
            case 'select':
                result = execution.final_frames()
            case 'assemble':
                result = execution.assemble(args.comparison)
            case 'report':
                result = {'report': str(execution_report(execution))}
        print(dump(result))
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(2, f'Long-video simulation: {error}\n')


if __name__ == '__main__':
    main()
