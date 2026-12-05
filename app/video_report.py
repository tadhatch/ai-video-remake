"""Self-contained local video inventory report with sampled visual inspection."""
from base64 import b64encode
from collections import defaultdict
from html import escape
from io import BytesIO
import json

import yaml
from PIL import Image

from .comfy import execution_seconds
from .masks import mask_preview
from .video_manifest import atomic_bytes
from .video_repair import project_file
from .video_media import digest
from .video_work import valid_frame, valid_snapshot

COLORS = {'pending': '#677483', 'valid': '#3778b9', 'empty': '#358b66', 'review_required': '#ac782b',
          'invalid': '#a85050', 'provider_failed': '#a34276', 'extraction_failed': '#c05340'}
CSS = """
body{font:16px system-ui;margin:24px auto;padding:0 18px;max-width:1200px;color:#e7edf4;background:#14181e}
h1,h2{line-height:1.2} table{border-collapse:collapse;width:100%} th,td{padding:.45em;text-align:left;border-bottom:1px solid #414b56}
pre{white-space:pre-wrap;overflow-wrap:anywhere} figure{margin:0} img{max-width:100%;height:auto;border-radius:4px}
.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}
article,details{padding:12px;border:1px solid #414b56;border-radius:6px;margin:10px 0}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px;margin:12px 0}
.metric{background:#1f2731;padding:12px;border-radius:6px} .metric strong{display:block;font-size:1.4rem}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:6px} .timeline{display:flex;height:65px;gap:2px}
.comparison{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:9px}
.contact{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:8px}
.contact figure{background:#232c38;padding:6px;border-radius:5px}
.players{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(390px,100%),1fr));gap:12px}
.players video{display:block;width:100%;max-height:460px;background:#0a1118}
.transitions{display:flex;flex-wrap:wrap;gap:8px}
.transitions button,select{background:#243041;color:inherit;border:1px solid #52677d;border-radius:5px;padding:.45em}
.bin{flex:1;display:flex;flex-direction:column-reverse;min-width:0}
.legend span{display:inline-block;margin:6px 12px 6px 0}.dot{display:inline-block;width:12px;height:12px;margin-right:4px}
"""


def thumbnail(image, label):
    image.thumbnail((320, 200))
    stream = BytesIO()
    image.save(stream, format='PNG')
    encoded = b64encode(stream.getvalue()).decode('ascii')
    label = escape(label)
    return f'<figure><img alt="{label}" src="data:image/png;base64,{encoded}"><figcaption>{label}</figcaption></figure>'


def timeline(manifest, *, playback=False, substitutions=()):
    low, high = manifest.db.execute('SELECT min(pts), max(pts) FROM frames').fetchone()
    count = 32
    bins = defaultdict(dict)
    colors = ({'Repaired': '#3778b9', 'Skipped': '#358b66', 'Unresolved': '#ac782b'} if playback else COLORS)
    if playback:
        key = (manifest.setting('last_repair') or {}).get('key')
        for row in manifest.rows():
            column = (row['pts'] - low) * count // (high - low + 1)
            status = playback_state(row, key, substitutions)
            bins[column][status] = bins[column].get(status, 0) + 1
    else:
        query = """SELECT CAST(((pts-?)*1.0)*?/? AS INTEGER),
                   CASE WHEN extraction_status='failed' THEN 'extraction_failed' ELSE analysis_status END,
                   count(*) FROM frames GROUP BY 1, 2"""
        for column, state, frames in manifest.db.execute(query, (low, count, high - low + 1)):
            bins[column][state] = frames
    base = manifest.time_base
    bars = []
    for index in range(count):
        amounts = bins[index]
        label = ', '.join(f'{name}: {value}' for name, value in amounts.items()) or 'No frames'
        spans = ''.join(f'<span style="flex:{value};background:{colors.get(name, "#677483")}"></span>'
                        for name, value in amounts.items())
        bars.append(f'<span class="bin" title="{escape(label)}">{spans}</span>')
    legend = ''.join(f'<span><i class="dot" style="background:{color}"></i>{name}</span>'
                     for name, color in colors.items())
    return (f'<div class="timeline">{"".join(bars)}</div><p>PTS range {low} to {high} ticks '
            f'({float(low*base):.3f} to {float(high*base):.3f} s)</p><p class="legend">{legend}</p>')


def example_rows(manifest):
    # Sample uniformly across the saved timeline and include distinct analysis outcomes.
    db = manifest.db
    count = db.execute("SELECT count(*) FROM frames WHERE extraction_status='extracted'").fetchone()[0]
    offsets = sorted({round(i * (count - 1) / 11) for i in range(12)}) if count else []
    frames = [db.execute("SELECT * FROM frames WHERE extraction_status='extracted' "
                         'ORDER BY frame_index LIMIT 1 OFFSET ?', (i,)).fetchone() for i in offsets]
    for state in COLORS:
        row = db.execute("SELECT * FROM frames WHERE extraction_status='extracted' AND analysis_status=? "
                         'ORDER BY frame_index LIMIT 1', (state,)).fetchone()
        if row is not None:
            frames.append(row)
    for order in ('ASC', 'DESC'):
        row = db.execute(f"SELECT * FROM frames WHERE repair_status='completed' "
                         f"ORDER BY frame_index {order} LIMIT 1").fetchone()
        if row is not None:
            frames.append(row)
    return sorted({row['frame_index']: row for row in frames}.values(), key=lambda row: row['frame_index'])


def frame_card(manifest, row):
    frame_label = escape(row['frame_id'])
    timestamp = float(row['pts'] * manifest.time_base)
    header = (f'<h3>{frame_label}</h3><p>PTS {row["pts"]} ({timestamp:.3f} s) · {escape(row["analysis_status"])}'
              f' · {escape(row["repair_status"])}</p>')
    detail = ''
    try:
        if not valid_frame(manifest, row) or (row['mask_path'] and not valid_snapshot(manifest, row)):
            raise OSError('Artifact failed hash validation')
        with Image.open(manifest.artifact(row['frame_path'])) as image:
            source = image.convert('RGB')
        thumbnails = thumbnail(source.copy(), 'Extracted frame')
        mask = None
        if row['mask_path']:
            with Image.open(manifest.artifact(row['mask_path'])) as image:
                mask = image.convert('L')
            thumbnails += thumbnail(mask_preview(source, mask), 'Mask overlay')
        if row['repair_status'] == 'completed' and row['output_path']:
            output = project_file(manifest, row['output_path'])
            if digest(output) != row['output_sha256']:
                raise OSError('Repaired output hash changed')
            with Image.open(output) as image:
                repaired = image.convert('RGB')
            thumbnails += thumbnail(repaired.copy(), 'Verified repair')
            box = mask.getbbox() if mask else None
            if box:
                left, top, right, bottom = box
                crop = (max(0, left-12), max(0, top-12), min(source.width, right+12), min(source.height, bottom+12))
                size = (2*(crop[2]-crop[0]), 2*(crop[3]-crop[1]))
                for image, label in ((source, 'Before · 2× crop'), (repaired, 'After · 2× crop')):
                    thumbnails += thumbnail(image.crop(crop).resize(size, Image.Resampling.NEAREST), label)
            attempt = manifest.db.execute('SELECT * FROM repair_attempts WHERE id=?',
                                          (row['repair_attempt_id'],)).fetchone()
            if attempt:
                elapsed = attempt['elapsed_seconds']
                timing = f'{elapsed:.2f} s client work' if elapsed is not None else 'Client time unrecorded'
                receipt_path = project_file(manifest, f"{attempt['job_path']}/job.yaml")
                if receipt_path.is_file():
                    receipt = yaml.safe_load(receipt_path.read_text())
                    backend = receipt.get('backend_execution_seconds')
                    if backend is None:
                        times = [seconds for request in receipt.get('requests', [])
                                 if (seconds := execution_seconds(request.get('history', {}))) is not None]
                        backend = sum(times) if times else None
                    if backend is not None:
                        timing += f' · {backend:.2f} s backend execution'
                    if receipt.get('recovered_from_backend_history'):
                        timing += ' · recovered from backend history'
                settings = json.loads(attempt['settings'])
                detail = (f'<p>Outside-mask pixels verified · {attempt["requests"]} requests · {timing}</p>'
                          '<details><summary>Repair settings and job receipt</summary>'
                          f'<pre>{escape(json.dumps({"job": attempt["job_path"], **settings}, indent=2))}</pre></details>')
        elif row['repair_status'] == 'skipped':
            detail = '<p>Original PNG · zero inference requests</p>'
        if row['repair_error']:
            detail += f'<p>{escape(row["repair_error"])}</p>'
    except (OSError, ValueError):
        thumbnails = '<p>Frame or mask artifact is missing or unreadable. Run video-resume to validate.</p>'
    return f'<article>{header}<div class="comparison">{thumbnails}</div>{detail}</article>'


def playback_state(row, repair_key, substitutions):
    if row['frame_index'] in substitutions:
        return 'Unresolved'
    if row['repair_status'] == 'skipped':
        return 'Skipped'
    if row['repair_status'] == 'completed' and row['repair_key'] == repair_key:
        return 'Repaired'
    return 'Unresolved'


def contact_sheet(manifest, *, playback=False, substitutions=()):
    boundary = manifest.db.execute("""SELECT before.frame_index FROM frames before
        JOIN frames after ON after.frame_index=before.frame_index+1
        WHERE (before.repair_status='completed' AND after.repair_status='skipped')
        OR (before.repair_status='skipped' AND after.repair_status='completed')
        ORDER BY before.frame_index LIMIT 1""").fetchone()
    if boundary is None:
        boundary = manifest.db.execute("""SELECT frame_index FROM frames
            WHERE repair_status='completed' ORDER BY frame_index LIMIT 1""").fetchone()
    start = max(0, boundary[0]-3) if boundary else 0
    rows = manifest.db.execute('SELECT * FROM frames WHERE frame_index>=? ORDER BY frame_index LIMIT 12', (start,))
    figures = []
    repair_key = (manifest.setting('last_repair') or {}).get('key')
    for row in rows:
        state = playback_state(row, repair_key, substitutions) if playback else row['repair_status']
        label = f'{row["frame_id"]} · {float(row["pts"] * manifest.time_base):.3f} s · {state}'
        try:
            if state in ('completed', 'Repaired'):
                path = project_file(manifest, row['output_path'])
                if digest(path) != row['output_sha256']:
                    raise OSError('Repaired output hash changed')
            elif row['frame_path']:
                path = manifest.artifact(row['frame_path'])
            else:
                raise OSError('Frame has not been extracted')
            with Image.open(path) as image:
                figures.append(thumbnail(image.convert('RGB'), label))
        except (OSError, ValueError, TypeError):
            figures.append(f'<figure><figcaption>{escape(label)}</figcaption><p>Image unavailable</p></figure>')
    return f'<div class="contact">{"".join(figures)}</div>'


def report(manifest, summary, *, playback='', filename='report.html', substitutions=()):
    metadata = manifest.metadata
    stream = metadata['video']
    errors = manifest.db.execute(
        """SELECT frame_id, pts, extraction_error, analysis_error, extraction_status, analysis_status FROM frames
        WHERE extraction_error IS NOT NULL OR analysis_error IS NOT NULL
        OR extraction_status != 'extracted' OR analysis_status IN ('pending', 'review_required')
        ORDER BY (extraction_error IS NULL AND analysis_error IS NULL), frame_index LIMIT 100""")
    rows = ''.join(f'<tr><td>{escape(row[0])}</td><td>{row[1]}</td><td>'
                   f'{escape(" · ".join(item for item in (row[4], row[5], row[2], row[3]) if item))}</td></tr>'
                   for row in errors)
    title = escape(manifest.directory.name)
    metrics = [('Frames', summary['total_frames']), ('Successful analyses', summary['successful_analysis_frames']),
               ('Repair', summary['requires_repair']), ('Skip', summary['eligible_for_skipping']),
               ('Pending analysis', summary['pending_analysis_frames']), ('Review', summary['requires_review']),
               ('Failed', summary['failed_frames'])]
    counters = ''.join(f'<div class="metric"><strong>{value:,}</strong>{label}</div>' for label, value in metrics)
    repairs = dict(manifest.db.execute('SELECT repair_status, count(*) FROM frames GROUP BY repair_status'))
    repair_counts = ' · '.join(f'{value:,} {key}' for key, value in sorted(repairs.items()))
    attempts, actual = manifest.db.execute('SELECT count(*), coalesce(sum(requests),0) FROM repair_attempts').fetchone()
    repair_progress = (f'<p>Recorded repair attempts {attempts:,} · acknowledged inference requests {actual:,} · '
                       f'ready frames remaining {repairs.get("ready", 0):,}</p>') if attempts else ''
    errors_repair = manifest.db.execute("""SELECT f.frame_id, f.pts, a.state, a.error, a.job_path
        FROM repair_attempts a JOIN frames f ON f.frame_index=a.frame_index
        WHERE a.state IN ('failed','corrupt','uncertain') ORDER BY a.id DESC LIMIT 100""")
    failed_rows = ''.join(f'<tr><td>{escape(row[0])}</td><td>{row[1]}</td>'
                          f'<td>{escape(" · ".join(value for value in row[2:] if value))}</td></tr>'
                          for row in errors_repair)
    time = summary['estimated_execution_seconds']
    stored = summary['storage']
    workload = [
        ('Estimated requests for all approved masks', f'{summary["estimated_inference_requests"]:,}'),
        ('Estimated pixels for all approved masks', f'{summary["estimated_inference_pixels"]:,}'),
        ('Estimated backend wall time', f'{time:.1f} s' if time is not None else 'No benchmark supplied'),
        ('Recorded PNG storage', f'{stored["recorded_png_bytes"]:,} bytes'),
        ('Observed active mask storage', f'{stored["observed_active_mask_bytes"]:,} bytes'),
        ('Estimated remaining PNG storage', f'{stored["estimated_remaining_png_bytes"]:,} bytes'),
    ]
    estimates = ''.join(f'<tr><th>{label}</th><td>{value}</td></tr>' for label, value in workload)
    cards = ''.join(frame_card(manifest, row) for row in example_rows(manifest))
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · {"Playback" if playback else "Video frame plan"}</title><style>{CSS}</style><body>
<h1>{title} · {"Playback" if playback else "Video frame plan"}</h1>
<p>{escape(stream.get('codec_name', 'Unknown codec'))} · {stream['width']} × {stream['height']} ·
{len(metadata['audio'])} audio · {len(metadata['subtitles'])} subtitle streams ·
presentation time base {manifest.time_base}</p>
<div class="metrics">{counters}</div>
<h2>Timeline and frame status</h2>{timeline(manifest, playback=bool(playback), substitutions=substitutions)}
<p>Repair states · {escape(repair_counts)}</p>
{repair_progress}
{playback}
<h2>Consecutive frames</h2>{contact_sheet(manifest, playback=bool(playback), substitutions=substitutions)}
<h2>Workload and storage</h2>
<table><tbody>{estimates}</tbody></table>
<details><summary>Full counts, planning settings and estimate basis</summary>
<pre>{escape(json.dumps(summary, indent=2))}</pre></details>
<h2>Sampled frames and masks</h2><div class="gallery">{cards}</div>
<h2>Errors and unresolved frames</h2>
<p>Showing up to 100 recorded diagnostics. The manifest retains all frame records.</p>
<table><thead><tr><th>Frame</th><th>PTS</th><th>Diagnostic</th></tr></thead><tbody>{rows}{failed_rows}</tbody></table>
<details><summary>Source metadata including audio, subtitles, rotation and color</summary>
<pre>{escape(json.dumps(metadata, indent=2))}</pre></details></body></html>"""
    destination = manifest.artifact(filename)
    atomic_bytes(destination, html.encode())
    return destination
