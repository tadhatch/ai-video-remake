"""Offline temporal diagnostics with VFR timelines and playback seeking."""
import json
from fractions import Fraction
from html import escape
from pathlib import Path

from .video_assembly import read_receipt
from .video_manifest import atomic_bytes
from .video_playback import local_link, video_widget

STYLE = """
:root{color-scheme:dark;background:#141a22;color:#e9edf3;font:15px system-ui}
body{margin:28px auto;padding:0 18px;max-width:1320px}section{margin:26px 0}
a{color:#9cc7ff}table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:8px;border-bottom:1px solid #3b4858}
video{width:100%;max-height:380px;background:#111}article{padding:12px;background:#202a37;border-radius:7px;margin:12px 0}
canvas{width:100%;height:165px;display:block;background:#19222d;border-radius:6px;margin:8px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(310px,100%),1fr));gap:12px}
.crops{display:flex;gap:10px;overflow-x:auto}.crops figure{flex:0 0 auto;margin:0}.crops img{image-rendering:pixelated;height:auto;display:block}
button,select{padding:6px;background:#28374b;color:inherit;border:1px solid #577398;border-radius:4px;cursor:pointer}
pre{white-space:pre-wrap;overflow-wrap:anywhere}details{padding:8px 0}
"""

SCRIPT = """
const data=JSON.parse(document.getElementById('temporal-data').textContent);
const origin=Number(data.first);
const end=Number(data.last);
const number=v=>typeof v==='string'&&v.includes('/')?Number(v.split('/')[0])/Number(v.split('/')[1]):Number(v);
const players=[...document.querySelectorAll('video[data-origin]')];
const speed=document.getElementById('diagnostic-speed');
speed.addEventListener('change',()=>players.forEach(v=>v.playbackRate=Number(speed.value)));
function seek(pts) {
  for(const video of players){
    video.pause(); const time=Math.max(0,pts-Number(video.dataset.origin));
    if(Number.isFinite(video.duration))video.currentTime=Math.min(time,video.duration);
    else video.addEventListener('loadedmetadata',()=>video.currentTime=Math.min(time,video.duration),{once:true});
  }
}
document.querySelectorAll('[data-temporal-seek]').forEach(button=>
  button.addEventListener('click',()=>seek(Number(button.dataset.temporalSeek))));
const series=[
 ['observed','Observed RGB change · original vs assembled'],
 ['local_color_discontinuity','Color discontinuity · Lab chroma'],
 ['local_edge_discontinuity','Edge discontinuity · luma gradient'],
 ['masked_rgb_error','Temporal error · masked RGB'],
 ['confidence','Local motion confidence · reliable fraction']
];
for(const [field,label] of series){
  const canvas=document.querySelector('[data-series="'+field+'"]');
  const ctx=canvas.getContext('2d'), w=canvas.width,h=canvas.height,left=55,right=w-16,top=26,bottom=h-25;
  const x=t=>left+(number(t)-origin)/Math.max(end-origin,.000001)*(right-left);
  const choose=(row,mode)=>field==='confidence'?row.confidence?.local_reliable_fraction:
    field==='observed'?row.raw?.[mode==='raw'?'original_frame_difference':'assembled_frame_difference']:row[mode]?.[field];
  const maximum=field==='confidence'?1:data.rows.reduce((value,row)=>
    Math.max(value,choose(row,'raw')||0,choose(row,'compensated')||0),1);
  const y=v=>bottom-v/maximum*(bottom-top);
  ctx.clearRect(0,0,w,h);
  ctx.font='14px system-ui';ctx.fillStyle='#e9edf3';ctx.fillText(label,left,18);
  ctx.strokeStyle='#586879';ctx.beginPath();ctx.moveTo(left,top);ctx.lineTo(left,bottom);ctx.lineTo(right,bottom);ctx.stroke();
  ctx.fillStyle='#b6c3d1';ctx.fillText(maximum.toFixed(1),5,top+7);
  ctx.fillText(origin.toFixed(3)+' s',left,bottom+18);ctx.fillText(end.toFixed(3)+' s',right-66,bottom+18);
  for(const row of data.rows){
    if(row.scene_cut || row.transition==='repaired to original' || row.transition==='original to repaired'){
      ctx.strokeStyle=row.scene_cut?'#f19c70':'#546788';
      ctx.setLineDash([3,3]);ctx.beginPath();ctx.moveTo(x(row.pts),top);ctx.lineTo(x(row.pts),bottom);ctx.stroke();
      ctx.setLineDash([]);
    }
  }
  for(const mode of (field==='confidence'?['compensated']:['raw','compensated'])){
    ctx.fillStyle=ctx.strokeStyle=mode==='raw'?'#aad4ff':'#72dcaf';
    let previous=null;
    for(const row of data.rows){
      const value=choose(row,mode);
      if(typeof value!=='number'){previous=null;continue;}
      const point=[x(row.pts),y(value)];
      if(previous){ctx.beginPath();ctx.moveTo(...previous);ctx.lineTo(...point);ctx.stroke();}
      ctx.beginPath();ctx.arc(...point,3,0,2*Math.PI);ctx.fill();previous=point;
    }
  }
  canvas.addEventListener('click',e=>{
    const bounds=canvas.getBoundingClientRect(), raw=(e.clientX-bounds.left)/bounds.width*w;
    const pts=origin+(raw-left)/(right-left)*(end-origin);
    if(data.rows.length){
      const nearest=data.rows.reduce((a,b)=>Math.abs(number(a.pts)-pts)<Math.abs(number(b.pts)-pts)?a:b);
      seek(number(nearest.pts));
    }
  });
}
"""


def time_value(value):
    return float(Fraction(value))


def shots(manifest, directory, data):
    sources = []
    for label, name in (('Repaired preview', 'preview'), ('Original and repaired comparison', 'comparison')):
        record = read_receipt(manifest, name) if data['kind'] == 'verified lossless assembly' else None
        if record:
            uri = local_link(directory, record['output'])
            origin = Fraction(record['summary']['timeline_origin_seconds'])
            sources.append(f'<article><h3>{label}</h3>{video_widget(uri, label, origin)}</article>')
    for name, label in (('control_preview', 'Simulated diagnostic candidate'),
                        ('ground_truth_preview', 'Undamaged ground truth')):
        path = data.get(name)
        if path:
            uri = local_link(directory, path)
            sources.append(f'<article><h3>{label}</h3>{video_widget(uri, label, Fraction(data["first_pts"]))}</article>')
    if not sources:
        uri = local_link(directory, data['candidate'])
        sources.append(f'<p><a href="{uri}">Open the analyzed lossless video</a></p>')
    return ''.join(sources)


def render(manifest, directory, data):
    rows = data['transitions']
    by_frame = {row['frame_index']: row for row in rows}
    ranks = []
    for item in data['ranked_transitions']:
        row = by_frame[item['frame_index']]
        pts = time_value(row['pts'])
        suspect = time_value(row['suspect_pts'])
        confidence = (row['confidence'] or {}).get('local_reliable_fraction')
        confidence_text = f'{confidence:.0%} locally reliable' if confidence is not None else 'Local confidence unavailable'
        pictures = ''.join(
            f'<figure><img src="{escape(asset["file"], quote=True)}" alt="{escape(asset["label"])}">'
            f'<figcaption>{escape(asset["label"])}</figcaption></figure>' for asset in item['images'])
        ranks.append(f'<article><h3>{row["previous_index"]} → {row["frame_index"]} · '
                     f'{escape(row["transition"])} · {pts:.3f} s</h3>'
                     f'<p>Suspect frame at {suspect:.3f} s · score {row["score"]:.2f} · '
                     f'{escape(row["score_basis"])} · {confidence_text}</p>'
                     f'<button data-temporal-seek="{pts:.9f}">Seek to transition</button> '
                     f'<button data-temporal-seek="{suspect:.9f}">Seek to suspect frame</button>'
                     f'<div class="crops">{pictures}</div><details><summary>Measurements</summary>'
                     f'<pre>{escape(json.dumps(row, indent=2))}</pre></details></article>')
    events = ''.join(f'<tr><td>{item["frame_index"]}</td><td>{time_value(item["pts"]):.3f} s</td>'
                     f'<td>{item["peak_score"]:.2f}</td><td><button data-temporal-seek="{time_value(item["pts"]):.9f}">'
                     'Seek</button></td></tr>' for item in data['ranked_frames'][:30])
    boundaries = []
    for row in rows:
        if row['scene_cut'] or row['transition'] in ('original to repaired', 'repaired to original'):
            label = 'Scene cut' if row['scene_cut'] else row['transition']
            pts = time_value(row['pts'])
            boundaries.append(f'<button data-temporal-seek="{pts:.9f}">{escape(label)} · {pts:.3f} s</button>')
        if len(boundaries) == 100:
            break
    graphs = ''.join(f'<canvas width="1160" height="165" data-series="{key}" '
                     f'aria-label="{label}"></canvas>' for key, label in
                     (('observed', 'Measured original and assembled frame change'),
                      ('local_color_discontinuity', 'Color'), ('local_edge_discontinuity', 'Edges'),
                      ('masked_rgb_error', 'Temporal error'), ('confidence', 'Motion confidence')))
    graph_data = json.dumps({'first': time_value(data['first_pts']), 'last': time_value(data['last_pts']),
                            'rows': [{key: row[key] for key in ('pts', 'transition', 'raw', 'compensated', 'scene_cut',
                                                                'confidence')} for row in rows]},
                            separators=(',', ':'))
    cut_times = ', '.join(f'{time_value(value):.3f} s' for value in data['cut_pts']) or 'none'
    title = escape(data['video'])
    width, height = data['analysis_dimensions']
    reference = 'Undamaged ground truth' if data['ground_truth_directory'] else 'Original decoded frames'
    injections = ''.join(f'<li>Frame {escape(index)} · {escape(effect)}</li>'
                         for index, effect in data.get('injected_events', {}).items())
    labeled_controls = f'<details><summary>Known fixture injections</summary><ul>{injections}</ul></details>' if injections else ''
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title} · Temporal diagnostics</title>
<style>{STYLE}</style><body><h1>{title} · Temporal diagnostics</h1>
<p>{data['frames']} frames · {width}×{height} analysis · {data['measured_seconds']:.3f} s measured ·
{reference} · {escape(data['kind'])}</p>
<section><h2>Playback</h2><label>Speed <select id="diagnostic-speed"><option value="0.25">0.25×</option>
<option value="0.5">0.5×</option><option value="1" selected>1×</option></select></label>
<div class="grid">{shots(manifest, directory, data)}</div>
<p>{' '.join(boundaries) or 'No scene cuts or repair transitions'}</p></section>
<section><h2>Temporal timelines</h2>
<p>The observed-change chart shows original frames in blue and assembled frames in green.
Other charts show raw in blue and motion-compensated in green. Orange markers exclude scene cuts. Other markers identify
repair-to-skip or skip-to-repair transitions. Click a timeline to seek.</p>{graphs}
<p>Detected scene cuts: {cut_times}. Per-pair intervals and rate-adjusted scores are in the measurements.</p></section>
<section><h2>Ranked suspect frames</h2><table><thead><tr><th>Frame</th><th>Source PTS</th>
<th>Peak transition score</th><th>Playback</th></tr></thead><tbody>{events}</tbody></table>{labeled_controls}</section>
<section><h2>Magnified consecutive-frame comparisons</h2>{''.join(ranks) or '<p>No scored mask transitions.</p>'}</section>
<section><h2>Diagnostic scope</h2><p>Scores measure changes in repair error relative to the reference.
Optical flow uses the reference sequence, excludes unreliable pixels, and falls back to raw measurements
when local coverage is too low. Scores are heuristic and raw fallback scores can include alignment error.
Scene cuts are detected heuristically. Source timing uses the recorded presentation timestamps.</p>
<p><a href="diagnostics.json">Complete diagnostics JSON</a></p></section>
<script type="application/json" id="temporal-data">{graph_data}</script><script>{SCRIPT}</script></body></html>"""
    path = directory / 'report.html'
    atomic_bytes(path, html.encode())
    return path
