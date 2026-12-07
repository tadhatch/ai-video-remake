"""Phase 6H.1 CPU benchmark over verified repairs and existing authored controls."""
import argparse
from dataclasses import dataclass
from fractions import Fraction
from html import escape
from io import BytesIO
import json
from math import lcm
from pathlib import Path
import runpy
from statistics import mean
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

import cv2
import numpy as np
import yaml
from PIL import Image, ImageChops, ImageDraw

from app.adaptive_composite import METHODS, apply, spatial_variants, stabilize, temporal_pair
from app.config import ROOT, configuration_directory, projects_directory
from app.inpaint import validate_mask, validate_output
from app.native_restore import render_clip
from app.postprocess import read_job
from app.postprocess_cli import video_jobs
from app.regional_review import measured
from app.temporal_metrics import MotionOptions, Sample, lab_and_edge, measure_pair
from app.video_manifest import Manifest
from app.video_media import digest, frame_inventory, probe_video


@dataclass
class Frame:
    index: int
    pts: Fraction
    duration: Fraction
    source: Path
    raw: Path
    mask: Path
    truth: Path
    cut: bool = False


def stills(project):
    helpers = runpy.run_path(str(ROOT/'scripts/postprocess-acceptance.py'))
    for name, fixture in helpers['STILLS']:
        job, truth = helpers['still'](project, name, fixture)
        receipt = yaml.safe_load((job.job/'job.yaml').read_text())
        yield fixture, 'saved generative repair', [
            Frame(0, Fraction(0), Fraction(1), Path(receipt['input_frame']),
                  job.job/'image-000.png', job.job/'mask.png', truth)]


def videos(project):
    for name in ('phase3b-motion', 'phase3b-vfr'):
        truth = (project/'fixtures/phase3b-motion/reference' if name == 'phase3b-motion'
                 else project/'benchmarks/phase4b-spatial/vfr-reference')
        frames = []
        with Manifest.open(project/'videos'/name) as manifest:
            jobs = {index: (job, sha) for index, job, sha in video_jobs(manifest)}
            for row in manifest.rows():
                index = row['frame_index']
                src, mask = map(manifest.artifact, (row['frame_path'], row['mask_path']))
                if digest(src) != row['frame_sha256'] or digest(mask) != row['mask_sha256']:
                    raise ValueError(f'Saved video artifacts changed: {name}/{index}')
                job, sha = jobs[index]
                if job:
                    inputs = read_job(job, sha)
                    if inputs.hashes['mask_sha256'] != row['mask_sha256'] or inputs.hashes['source_sha256'] != row['frame_sha256']:
                        raise ValueError('Approved video input differs from the saved still job')
                frames.append(Frame(index, row['pts']*manifest.time_base, row['duration_ticks']*manifest.time_base,
                                    src, job/'image-000.png' if job else src, mask, truth/f"{row['frame_id']}.png"))
        yield name, 'saved generative repair', frames


def controls(project):
    for name in ('phase4a-controls', 'phase4c-motion-controls'):
        folder = project/'fixtures'/name
        receipt = json.loads((folder/'control.json').read_text())
        frames = []
        video = folder/receipt['original']
        if digest(video) != receipt['original_sha256']:
            raise ValueError('Synthetic control timeline changed')
        stream = probe_video(video)[0]['video']
        timing = list(frame_inventory(video, stream))
        time_base = Fraction(stream['time_base'])
        cuts = set(receipt.get('scene_cuts', []))
        cuts.update(int(index) for index, desc in receipt['injected_events'].items() if 'scene boundary' in desc)
        for index, file in enumerate(sorted((folder/'original').glob('frame-*.png'))):
            key = file.name
            hashes = receipt['frame_hashes']
            for role, sha in hashes[key if key in hashes else file.stem].items():
                role = {'mask': 'masks','ground_truth': 'truth'}.get(role,role)
                if digest(folder/role/key) != sha:
                    raise ValueError(f'Synthetic fixture hash changed: {folder}/{role}/{key}')
            _, pts, _, duration, _ = timing[index]
            frames.append(Frame(index, pts*time_base, duration*time_base, file, folder/'candidate'/key,
                                folder/'masks'/key, folder/'truth'/key, index in cuts))
        if len(frames) != len(timing):
            raise ValueError('Synthetic frame inventory changed')
        yield name, 'saved authored control, no inference', frames


def open_image(path):
    with Image.open(path) as img:
        return img.convert('RGB')


def annotation(truth, name, index):
    if name == 'phase4c-motion-controls':
        mask = Image.new('L',truth.size)
        x = 33+index*3
        ImageDraw.Draw(mask).rectangle((x-11,37,x+11,63),fill=255)
        return mask
    # Evaluation-only palette proxy for the authored sailboat fixtures.
    r,g,b = np.asarray(truth).astype(np.int16).transpose(2,0,1)
    valid = ((r-g > 10) & (r-b > 16)) | ((r > 155) & (g > 145) & (b > 98) & (r-b > 8))
    return Image.fromarray(np.where(valid,255,0).astype(np.uint8))


def emit_visuals(folder, label, source, truth, mask, outputs, maps, color_mask=None):
    directory = folder/'visuals'/label
    directory.mkdir(parents=True)
    box = mask.getbbox()
    if not box:
        return []
    x,y,right,bottom = box
    focus = (max(0,x-18),max(0,y-18),min(source.width,right+18),min(source.height,bottom+18))
    panels = []
    for name, image in [('source',source), ('truth',truth), *outputs.items()]:
        path = directory/f'{name}.png'
        image.crop(focus).save(path)
        if name not in ('source','truth'):
            delta = np.asarray(ImageChops.difference(image,truth).crop(focus)).astype(np.uint16).mean(axis=2)
            heat = cv2.applyColorMap(np.minimum(delta*2,255).astype(np.uint8),cv2.COLORMAP_INFERNO)
            Image.fromarray(cv2.cvtColor(heat,cv2.COLOR_BGR2RGB)).save(directory/f'{name}-difference.png')
            weight = maps[name]['weight']
            Image.fromarray(np.rint(np.clip(weight,0,1)*255).astype(np.uint8)).crop(focus).save(
                directory/f'{name}-weight.png')
        panels.append(name)
    _, edge = lab_and_edge(np.asarray(outputs['raw']))
    preview = np.array(outputs['raw'])
    chosen = (edge > 9) & (np.asarray(mask) > 0)
    preview[chosen] = (241,186,75)
    contours,_ = cv2.findContours(np.asarray(mask),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(preview, contours, -1, (247,120,175), 1)
    Image.fromarray(preview).crop(focus).save(directory/'contours.png')
    if color_mask:
        color_mask.crop(focus).save(directory/'evaluation-foreground.png')
    return panels


def playback_preview(master, path):
    def signature(file):
        stream = probe_video(file)[0]['video']
        base = Fraction(stream['time_base'])
        return [(row[1]*base,row[3]*base,row[4]) for row in frame_inventory(file,stream)]

    with TemporaryDirectory(dir=path.parent) as scratch:
        temporary = Path(scratch)/path.name
        subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(master),'-an','-c:v','libx264',
                        '-pix_fmt','yuv420p','-fps_mode','passthrough','-enc_time_base','demux',
                        '-bf','0','-movflags','+faststart',str(temporary)],check=True,capture_output=True)
        if signature(temporary) != signature(master):
            raise ValueError('Playback preview changed the verified presentation timeline')
        temporary.rename(path)


def add_previews(output, case):
    case['lossless_videos'] = case['videos']
    previews = {}
    for method, relative in case['lossless_videos'].items():
        master = output/relative
        path = master.with_name(master.stem+'-preview.mp4')
        playback_preview(master,path)
        previews[method] = str(path.relative_to(output))
    case['videos'] = previews



def process(name, origin, frames, folder):
    folder.mkdir()
    on_disk = {str(path): digest(path) for frame in frames for path in
               (frame.source,frame.raw,frame.mask,frame.truth)}
    frame_sets = {method: folder/'frames'/method for method in ('source','truth',*METHODS)}
    for path in frame_sets.values():
        path.mkdir(parents=True)
    options = MotionOptions()
    prior = {}
    previous_source = previous_mask = previous_raw = None
    samples = {}
    rows = []
    transitions = {method: [] for method in METHODS}
    visuals = {}
    weights_dir = folder/'weights'
    weights_dir.mkdir()
    for slot, frame in enumerate(frames):
        data = frame.source.read_bytes()
        source, raw, truth = map(open_image,(frame.source,frame.raw,frame.truth))
        mask = validate_mask(BytesIO(frame.mask.read_bytes()), source.size)
        active = bool(mask.getbbox())
        selected = np.asarray(mask) != 0
        source_pixels, truth_pixels = map(np.asarray,(source,truth))
        if np.any(source_pixels[~selected] != truth_pixels[~selected]):
            raise ValueError(f'Ground truth misaligned at {name}/{frame.index}')
        start = monotonic()
        variants = spatial_variants(source,raw,mask)
        spatial_seconds = monotonic()-start
        start = monotonic()
        raw_pixels = np.asarray(raw)
        pair, reason = (temporal_pair(previous_source,source_pixels,previous_mask,selected,frame.cut,
                                      previous_raw=previous_raw,raw=raw_pixels)
                        if previous_source is not None else (None,'first frame'))
        previous_source, previous_mask, previous_raw = source_pixels, selected, raw_pixels
        for method in ('combined-smooth','combined-motion'):
            variants[method] = stabilize(variants['combined'],prior.get(method),pair,reason,method)
            prior[method] = variants[method]
        temporal_seconds = monotonic()-start
        annotation_mask = (annotation(truth,name,frame.index) if name in ('phase4a-controls','phase4c-motion-controls')
                           and active else None)
        frame_data = {'index': frame.index, 'pts': str(frame.pts), 'duration': str(frame.duration),
                      'masked_pixels': int(selected.sum()), 'scene_cut': frame.cut, 'spatial_batch_seconds': spatial_seconds,
                      'temporal_batch_seconds': temporal_seconds, 'methods': {}}
        filename = f'{slot:03d}.png'
        (frame_sets['source']/filename).write_bytes(data)
        (frame_sets['truth']/filename).write_bytes(frame.truth.read_bytes())
        outputs = {}
        for method, correction in variants.items():
            output = apply(source,raw,mask,correction)
            validate_output(source,mask,output)
            target = frame_sets[method]/filename
            if active:
                output.save(target)
            else:
                target.write_bytes(data)
                if target.read_bytes() != data:
                    raise ValueError('Clean PNG changed')
            outputs[method] = output
            if active:
                np.savez_compressed(weights_dir/f'{slot:03d}-{method}.npz', **correction.maps)
            values = measured(truth,source,output,mask,annotation_mask) if active else {}
            if active:
                core = selected & (variants['band-relative'].maps['weight'] == 0)
                difference = np.abs(np.asarray(output).astype(float)-np.asarray(raw))
                values['core_rgb_change'] = float(difference[core].mean()) if core.any() else None
                _, raw_edges = lab_and_edge(np.asarray(raw))
                _, final_edges = lab_and_edge(np.asarray(output))
                values['core_gradient_change'] = float(np.abs(raw_edges-final_edges)[core].mean()) if core.any() else None
            frame_data['methods'][method] = {**(values or {}), **correction.details,
                                             'outside_mask_exact': True, 'clean_png_identical': not active}
            current = Sample(frame.index,frame.pts,active,source_pixels,np.asarray(output),selected,truth_pixels)
            if method in samples:
                if frame.cut:
                    transitions[method].append({'scene_cut': True, 'frame_index': frame.index})
                elif active or samples[method].repaired:
                    transitions[method].append(measure_pair(samples[method],current,options)[0])
            samples[method] = current
        rows.append(frame_data)
        if active:
            visuals[str(frame.index)] = emit_visuals(folder,str(frame.index),source,truth,mask,outputs,
                                                      {method: corr.maps for method,corr in variants.items()},annotation_mask)
    if any(digest(Path(path)) != sha for path,sha in on_disk.items()):
        raise ValueError('Source artifact changed during processing')
    videos = {}
    if len(frames) > 1:
        # Preserve the displayed interval to the next frame. Some VFR packet
        # durations do not cover the entire hold implied by the next PTS.
        holds = [b.pts-a.pts for a,b in zip(frames,frames[1:])] + [frames[-1].duration]
        if any(value <= 0 for value in holds):
            raise ValueError('Expected increasing source PTS and positive holds')
        mapping = [{'source_pts':str(frame.pts),'source_duration':str(hold)}
                   for frame,hold in zip(frames,holds)]
        for row, hold in zip(rows,holds):
            row['presentation_hold'] = str(hold)
        time_base = Fraction(1, lcm(*(value.denominator for value in [*holds, *(f.pts for f in frames)])))
        for method, path in frame_sets.items():
            target = folder/f'{method}.mp4'
            render_clip(path,target,mapping,time_base,lossless=True)
            videos[method] = f'{name}/{method}.mp4'
    return {'name':name,'origin':origin,'frames':rows,'transitions':transitions,
            'inputs':on_disk,'visuals':visuals,'videos':videos,
            'exact_outside_verified':True,'empty_png_exact':True}


KEYS = ('mae','luminance_mae','chroma_mae','boundary_mae','edge_magnitude_mae',
        'foreground_rgb_mae','background_rgb_mae','core_rgb_change','core_gradient_change')


def summarize(case):
    active = [frame for frame in case['frames'] if frame['masked_pixels']]
    def average(values):
        data = [value for value in values if value is not None]
        return mean(data) if data else None

    result = {}
    for method in METHODS:
        values = [frame['methods'][method] for frame in active]
        temporal = case['transitions'][method]
        spatial = {key: average([row.get(key) for row in values]) for key in KEYS}
        result[method] = {**spatial,
                          'variant_ms': average([row['variant_seconds']*1000 for row in values
                                                 if row.get('variant_seconds') is not None]),
                          'temporal_rgb_residual': average([(row.get('raw') or {}).get('masked_rgb_error')
                                                            for row in temporal]),
                          'transition_score': average([row.get('score') for row in temporal]),
                          'repair_to_skip': average([row.get('score') for row in temporal
                                                    if row.get('transition') == 'repaired to original']),
                          'propagated_pixels': sum(row.get('propagated_pixels',0) for row in values)}
    return result


SCRIPT = """
for(const block of document.querySelectorAll('.playback')){
 const files=JSON.parse(block.querySelector('script').textContent);
 const items=block.querySelectorAll('video');
 const [a,b]=items;
 const select=block.querySelector('select');
 const align=(x,y)=>{if(y.readyState && Math.abs(x.currentTime-y.currentTime)>.006)y.currentTime=x.currentTime};
 const change=()=>{const t=a.currentTime; b.src=files[select.value]; b.onloadedmetadata=()=>{b.currentTime=t;if(!a.paused)b.play().catch(()=>{})}};
 for(const key of Object.keys(files))select.add(new Option(key,key));
 select.value='combined';
 a.src=files.raw;
 select.onchange=change; change();
 for(const [x,y] of [[a,b],[b,a]]){
  x.onplay=()=>{align(x,y);if(y.paused&&y.readyState)y.play().catch(()=>{})};
  x.onpause=()=>{if(!y.paused)y.pause()};
  x.onseeked=()=>align(x,y);
 }
 a.ontimeupdate=()=>{if(!a.paused&&Math.abs(a.currentTime-b.currentTime)>.05)align(a,b)};
}
"""


def table(summary):
    metrics = ('mae','boundary_mae','luminance_mae','chroma_mae','foreground_rgb_mae',
               'background_rgb_mae','edge_magnitude_mae','core_gradient_change',
               'transition_score','temporal_rgb_residual','repair_to_skip','propagated_pixels','variant_ms')
    labels = ('RGB','Boundary jump','Luma','Chroma','Foreground','Background','Edge','Core gradient Δ',
              'Temporal','Temporal RGB residual','Repair → skip','Propagated pixels','Variant ms')
    rows = []
    for method, data in summary.items():
        cols = [f'{data[key]:.3f}' if data.get(key) is not None else '—' for key in metrics]
        rows.append(f'<tr><th>{method}</th>' + ''.join(f'<td>{value}</td>' for value in cols) + '</tr>')
    return ('<table><thead><tr><th>Method</th>'+''.join(f'<th>{key}</th>' for key in labels)
            +'</tr></thead><tbody>'+''.join(rows)+'</tbody></table>')


def report(output, cases):
    groups = []
    for origin in sorted({case['origin'] for case in cases}):
        members = [case for case in cases if case['origin']==origin]
        aggregate = {}
        for method in METHODS:
            aggregate[method] = {}
            for key in members[0]['summary'][method]:
                values = [case['summary'][method][key] for case in members
                          if case['summary'][method][key] is not None]
                aggregate[method][key] = mean(values) if values else None
        groups.append(f'<details><summary>Aggregate · {escape(origin)} ({len(members)} cases)</summary>'
                      f'{table(aggregate)}</details>')
    sections = []
    for case in cases:
        name = case['name']
        active = [frame for frame in case['frames'] if frame['masked_pixels']]
        timing = mean(frame['spatial_batch_seconds']*1000 for frame in active) if active else 0
        html = [f'<h2>{name}</h2><p>{escape(case["origin"])} · {len(case["frames"])} frames · '
                f'{timing:.2f} ms mean spatial batch per repaired frame</p>',table(case['summary'])]
        if case['videos']:
            options = json.dumps(case['videos'])
            html.append(f'<div class="playback"><label>Compare with raw <select></select></label>'
                        f'<script type="application/json">{options}</script>'
                        '<div class="grid"><video controls muted></video><video controls muted></video></div></div>')
        for index,names in case['visuals'].items():
            directory = f'{name}/visuals/{index}'
            figures = []
            evaluation = ('evaluation-foreground',) if (output/directory/'evaluation-foreground.png').exists() else ()
            for method in (*names,'contours',*evaluation):
                src = f'{directory}/{method}.png'
                extra = ''
                if method in METHODS:
                    extra = (f'<img src="{directory}/{method}-difference.png" alt="Error">'
                             f'<img src="{directory}/{method}-weight.png" alt="Correction weight">')
                figures.append(f'<figure><figcaption>{method}</figcaption><a href="{src}"><img src="{src}" alt="{method}"></a>{extra}</figure>')
            html.append(f'<details><summary>Frame {index} · magnified repair and context</summary>'
                        '<div class="grid">' + ''.join(figures) + '</div></details>')
        raw_best = [str(row['index']) for row in case['frames'] if row['masked_pixels']
                    and row['methods']['raw'].get('mae') is not None
                    and all(v['mae'] >= row['methods']['raw']['mae'] for v in row['methods'].values())]
        html.append(f'<p>Raw ties or wins masked RGB error at frame indices {", ".join(raw_best) or "none"}.</p>')
        sections.append('<section>'+''.join(html)+'</section>')
    (output/'review.html').write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Phase 6H.1 CPU compositing</title>'
        '<style>body{font:15px system-ui;margin:2rem;color:#243244}table{border-collapse:collapse}'
        'td,th{padding:.35rem;border:1px solid #ccc}section{border-top:1px solid #888}'
        '.grid{display:flex;flex-wrap:wrap;gap:.8rem}figure{margin:0}figure img{width:125px;display:block}'
        'video{width:min(46%,430px);margin:.4rem}summary{margin:.5rem;cursor:pointer}</style>'
        '<h1>Adaptive spatial and temporal compositing</h1><p>Correction weights follow each error map. '
        'Ground truth is used only for evaluation. Temporal scores exclude known cuts.</p>'
        '<p><a href="results.json">Frame measurements, timing, decisions and source hashes</a></p>'
        +''.join(groups)+''.join(sections)+f'<script>{SCRIPT}</script></html>')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='pvrs')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    configuration_directory()
    project = projects_directory()/args.project
    target = args.output or project/'benchmarks'/'phase6h1'
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as work:
        root = Path(work)/'report'
        root.mkdir()
        cases = []
        for group in (stills,videos,controls):
            for name,origin,frames in group(project):
                print(f'Processing {name}',flush=True)
                result = process(name,origin,frames,root/name)
                result['summary'] = summarize(result)
                add_previews(root,result)
                cases.append(result)
        configuration = {'fixed_band_widths_px': [2,6], 'relative_width': '0.6 × component depth; 1.5–8 px',
                         'color_lab_shift_cap': 14, 'nearest_lab_residual_cap': 20,
                         'screened_iterations': 32, 'screen_coefficient': '0.45 + 3.2 × edge protection',
                         'temporal_blend': .35, 'temporal_max_channel_change': 12,
                         'temporal_geometry_rgb_l2_limit': 24, 'temporal_gradient_limit': 6}
        (root/'results.json').write_text(json.dumps({'schema':1,'configuration':configuration,
                                                  'cases':cases},indent=2,allow_nan=False))
        report(root,cases)
        root.rename(target)
    print(target/'review.html')


if __name__ == '__main__':
    main()
