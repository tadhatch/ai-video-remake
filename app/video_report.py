"""Self-contained local video inventory report with sampled visual inspection."""
from base64 import b64encode
from collections import defaultdict
from html import escape
from io import BytesIO
import json

from PIL import Image

from .masks import mask_preview
from .video_manifest import atomic_bytes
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


def timeline(manifest):
    low, high = manifest.db.execute('SELECT min(pts), max(pts) FROM frames').fetchone()
    count = 32
    bins = defaultdict(dict)
    query = """SELECT CAST(((pts-?)*1.0)*?/? AS INTEGER),
               CASE WHEN extraction_status='failed' THEN 'extraction_failed' ELSE analysis_status END AS state,
               count(*) FROM frames GROUP BY 1, 2"""
    for column, state, frames in manifest.db.execute(query, (low, count, high - low + 1)):
        bins[column][state] = frames
    base = manifest.time_base
    bars = []
    for index in range(count):
        amounts = bins[index]
        label = ', '.join(f'{name}: {value}' for name, value in amounts.items()) or 'No frames'
        spans = ''.join(f'<span style="flex:{value};background:{COLORS.get(name, "#677483")}"></span>'
                        for name, value in amounts.items())
        bars.append(f'<span class="bin" title="{escape(label)}">{spans}</span>')
    legend = ''.join(f'<span><i class="dot" style="background:{color}"></i>{name}</span>'
                     for name, color in COLORS.items())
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
    return sorted({row['frame_index']: row for row in frames}.values(), key=lambda row: row['frame_index'])


def frame_card(manifest, row):
    frame_label = escape(row['frame_id'])
    header = f'<h3>{frame_label}</h3><p>PTS {row["pts"]} · {escape(row["analysis_status"])}</p>'
    try:
        if not valid_frame(manifest, row) or (row['mask_path'] and not valid_snapshot(manifest, row)):
            raise OSError('Artifact failed hash validation')
        with Image.open(manifest.artifact(row['frame_path'])) as image:
            source = image.convert('RGB')
        thumbnails = thumbnail(source.copy(), 'Extracted frame')
        if row['mask_path']:
            with Image.open(manifest.artifact(row['mask_path'])) as mask:
                thumbnails += thumbnail(mask_preview(source, mask.convert('L')), 'Mask overlay')
    except OSError:
        thumbnails = '<p>Frame or mask artifact is missing or unreadable. Run video-resume to validate.</p>'
    return f'<article>{header}<div class="pair">{thumbnails}</div></article>'


def report(manifest, summary):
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
    time = summary['estimated_execution_seconds']
    stored = summary['storage']
    workload = [
        ('Estimated inference requests', f'{summary["estimated_inference_requests"]:,}'),
        ('Estimated inference pixels', f'{summary["estimated_inference_pixels"]:,}'),
        ('Estimated backend wall time', f'{time:.1f} s' if time is not None else 'No benchmark supplied'),
        ('Recorded PNG storage', f'{stored["recorded_png_bytes"]:,} bytes'),
        ('Observed active mask storage', f'{stored["observed_active_mask_bytes"]:,} bytes'),
        ('Estimated remaining PNG storage', f'{stored["estimated_remaining_png_bytes"]:,} bytes'),
    ]
    estimates = ''.join(f'<tr><th>{label}</th><td>{value}</td></tr>' for label, value in workload)
    cards = ''.join(frame_card(manifest, row) for row in example_rows(manifest))
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · Video frame plan</title><style>{CSS}</style><body>
<h1>{title} · Video frame plan</h1>
<p>{escape(stream.get('codec_name', 'Unknown codec'))} · {stream['width']} × {stream['height']} ·
{len(metadata['audio'])} audio · {len(metadata['subtitles'])} subtitle streams ·
presentation time base {manifest.time_base}</p>
<div class="metrics">{counters}</div>
<h2>Timeline and frame status</h2>{timeline(manifest)}
<h2>Workload and storage</h2>
<table><tbody>{estimates}</tbody></table>
<details><summary>Full counts, planning settings and estimate basis</summary>
<pre>{escape(json.dumps(summary, indent=2))}</pre></details>
<h2>Sampled frames and masks</h2><div class="gallery">{cards}</div>
<h2>Errors and unresolved frames</h2>
<p>Showing up to 100 recorded diagnostics. The manifest retains all frame records.</p>
<table><thead><tr><th>Frame</th><th>PTS</th><th>Diagnostic</th></tr></thead><tbody>{rows}</tbody></table>
<details><summary>Source metadata including audio, subtitles, rotation and color</summary>
<pre>{escape(json.dumps(metadata, indent=2))}</pre></details></body></html>"""
    destination = manifest.artifact('report.html')
    atomic_bytes(destination, html.encode())
    return destination
