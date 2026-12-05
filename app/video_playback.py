"""Local playback controls and assembly receipts for the offline video report."""
import json
import os
from fractions import Fraction
from html import escape
from pathlib import Path
from urllib.parse import quote

from .regions import DimensionLimits, RepairOptions
from .video_assembly import list_assemblies, parse_time
from .video_report import playback_state, report
from .video_work import workload

SCRIPT = """
const players = Array.from(document.querySelectorAll('video[data-origin]'));
const linked = players.filter(player => player.dataset.link === 'yes');
const synchronize = document.getElementById('link-videos');
const rate = document.getElementById('playback-rate');
const timelinePosition = (video) => video.currentTime + Number(video.dataset.origin);
function seek(video, seconds) {
  if (!Number.isFinite(video.duration)) return;
  const position = Math.max(0, Math.min(video.duration, seconds - Number(video.dataset.origin)));
  if (Math.abs(video.currentTime - position) > 0.015) video.currentTime = position;
}
rate.addEventListener('change', () => {
  for (const player of players) player.playbackRate = Number(rate.value);
});
for (const origin of linked) {
  origin.addEventListener('play', () => {
    if (!synchronize?.checked) return;
    for (const video of linked) if (video !== origin && video.paused) {
      seek(video, timelinePosition(origin));
      video.play().catch(() => {});
    }
  });
  origin.addEventListener('pause', () => {
    if (!synchronize?.checked) return;
    for (const video of linked) if (!video.paused) video.pause();
  });
  origin.addEventListener('seeked', () => {
    if (!synchronize?.checked) return;
    for (const video of linked) if (video !== origin) seek(video, timelinePosition(origin));
  });
}
for (const button of document.querySelectorAll('[data-jump]')) {
  button.addEventListener('click', () => {
    for (const player of players) {
      player.pause();
      seek(player, Number(button.dataset.jump));
    }
  });
}
"""


def local_link(root, path):
    return escape(quote(os.path.relpath(path, root)), quote=True)


def video_widget(uri, label, origin, *, linked=False, muted=False):
    return (f'<video controls playsinline preload="metadata" data-origin="{float(origin):.9f}" '
            f'data-link="{"yes" if linked else "no"}" aria-label="{escape(label)}" '
            f'{"muted" if muted else ""} src="{uri}"></video>')


def track_line(track):
    line = f'{track["type"]} {track["source_index"]} · {track["source_codec"]} · {track["action"]}'
    if track['output_codec']:
        line += f' to {track["output_codec"]}'
    if track['reason']:
        line += f' · {track["reason"]}'
    return f'<li>{escape(line)}</li>'


def playback_content(manifest, records, substitutions):
    metadata = manifest.metadata
    source = Path(metadata['source'])
    source_uri = local_link(manifest.directory, source)
    compatible = (source.suffix.lower() in ('.mp4', '.m4v') and metadata['video']['codec_name'] == 'h264'
                  and metadata['video'].get('pix_fmt') in ('yuv420p', 'yuvj420p')
                  and all(track['codec_name'] in ('aac', 'mp3') for track in metadata['audio']))
    source_origin = parse_time(metadata['format'].get('start_time')) or 0
    original = (video_widget(source_uri, 'Original source', source_origin, linked=True, muted=True)
                if compatible else '<p>Use the comparison player to view the original alongside the repair.</p>')
    display = [f'<article><h3>Original source</h3>{original}<p><a href="{source_uri}">Open original file</a></p></article>']
    preview = next((r for r in records if r['profile'] == 'preview' and r['name'] == 'preview'), None)
    if preview is None:
        preview = next((r for r in records if r['profile'] == 'preview'), None)
    for record in records:
        profile = record['profile']
        uri = local_link(manifest.directory, record['output'])
        receipt_uri = local_link(manifest.directory, record['receipt'])
        label = f'{record["name"]} · {profile}'
        player = video_widget(uri, label, Fraction(record['summary']['timeline_origin_seconds']),
                              linked=compatible and record is preview) if profile != 'master' else ''
        checks = record['verification']
        stats = (f'{checks["frame_count"]} frames · {record["output_bytes"]:,} bytes · '
                 f'{record["elapsed_seconds"]:.3f} s assembly · final frame '
                 f'{float(Fraction(checks["final_frame_seconds"])):.6f} s')
        if checks['lossless_frames_verified'] is not None:
            stats += f' · {checks["lossless_frames_verified"]} pixel-exact decoded frames'
        tracks = ''.join(track_line(track) for track in checks['tracks'])
        fallback_rows = ''.join(f'<li>Frame {s["frame_index"]} · {escape(s["state"])} · '
                                f'{escape(s["reason"])}</li>' for s in record['summary']['substitutions'])
        display.append(f'<article><h3>{escape(label)}</h3>{player}<p>{stats}</p>'
                       f'<p><a href="{uri}">Open {escape(profile)} video</a> · <a href="{receipt_uri}">Assembly receipt</a></p>'
                       f'{f"<ul>{tracks}</ul>" if tracks else ""}'
                       f'{f"<h4>Original frame substitutions</h4><ul>{fallback_rows}</ul>" if fallback_rows else ""}'
                       '<details><summary>Encoding and verification details</summary>'
                       f'<pre>{escape(json.dumps({"settings": record["summary"]["settings"], "verification": checks}, indent=2))}'
                       '</pre></details></article>')
    base = manifest.time_base
    key = (manifest.setting('last_repair') or {}).get('key')
    buttons = []
    previous = None
    for row in manifest.rows():
        state = playback_state(row, key, substitutions)
        if previous is not None and {previous[1], state} == {'Repaired', 'Skipped'}:
            pts = float(row['pts'] * base)
            buttons.append(f'<button type="button" data-jump="{pts:.9f}">'
                           f'{previous[0]} → {row["frame_index"]} · {previous[1]} → {state} · {pts:.3f} s</button>')
            if len(buttons) == 100:
                break
        previous = row['frame_index'], state
    link = (' <label><input type="checkbox" id="link-videos" checked> Link original and repaired</label>'
            if compatible and preview else '')
    review = manifest.artifact('assemblies/playback-review.txt')
    observation = (f'<p class="playback-review">{escape(review.read_text(encoding="utf-8").strip())}</p>'
                   if review.is_file() else '')
    return ('<section><h2>Playback</h2><label>Speed <select id="playback-rate">'
            '<option value="0.25">0.25×</option><option value="0.5">0.5×</option>'
            '<option value="1" selected>1×</option><option value="2">2×</option></select></label>'
            f'{link}<div class="players">{"".join(display)}</div>'
            f'<h3>Repair and skip transitions</h3><div class="transitions">{"".join(buttons) or "No recorded transitions"}</div>'
            f'{observation}</section><script>{SCRIPT}</script>')


def playback_report(manifest):
    records = list_assemblies(manifest)
    primary = next((record for record in records if record['name'] == 'preview'), None)
    substitutions = {item['frame_index'] for item in primary['summary']['substitutions']} if primary else set()
    summary = workload(manifest, RepairOptions(), (512, 512), DimensionLimits())
    return report(manifest, summary, playback=playback_content(manifest, records, substitutions),
                  filename='playback.html', substitutions=substitutions)
