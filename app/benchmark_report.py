"""Offline visual comparisons and ground-truth metrics for regional repairs."""
from base64 import b64encode
from functools import partial
import hashlib
from html import escape
from io import BytesIO
import json
from math import log10
from statistics import fmean
from struct import iter_unpack

import yaml
from PIL import Image, ImageChops

from .masks import mask_preview
from .regions import InferencePlan, Region, connected_components, draw_plan


def quality_metrics(reference, damaged, output, mask):
    """Measure RGB repair error and changes across the inner mask boundary."""
    if any(image.size != mask.size for image in (reference, damaged, output)):
        raise ValueError('Metric images and mask must have matching dimensions')
    width, height = mask.size
    approved = mask.convert('L').tobytes()
    truth, before, after = (list(iter_unpack('BBB', image.convert('RGB').tobytes()))
                            for image in (reference, damaged, output))
    absolute = squared = boundary_error = outside = outside_max = edges = 0
    tiles = {}
    for index, allowed in enumerate(approved):
        if not allowed:
            error = max(abs(a - b) for a, b in zip(before[index], after[index]))
            outside += bool(error)
            outside_max = max(outside_max, error)
            continue
        y, x = divmod(index, width)
        tiles.setdefault((y // 8, x // 8), []).append(index)
        for a, b in zip(truth[index], after[index]):
            absolute += abs(a - b)
            squared += (a - b) ** 2
        neighbors = (index - 1 if x else index, index + 1 if x + 1 < width else index,
                     index - width if y else index, index + width if y + 1 < height else index)
        for adjacent in neighbors:
            if not approved[adjacent]:
                edges += 1
                boundary_error += sum(abs((a - b) - (c - d)) for a, b, c, d in
                                      zip(after[index], after[adjacent], truth[index], truth[adjacent]))
    count = 3 * sum(map(len, tiles.values()))
    tile_scores = [(len(tile), masked_tile_ssim(truth, after, tile))
                   for tile in tiles.values() if len(tile) >= 2]
    weight = sum(n for n, _ in tile_scores)
    return {'mae': absolute / count if count else None,
            'psnr_db': (10 * log10(255 ** 2 * count / squared) if squared else '∞') if count else None,
            'ssim': sum(n * score for n, score in tile_scores) / weight if weight else None,
            'boundary_mae': boundary_error / (3 * edges) if edges else None,
            'outside_changed_pixels': outside, 'outside_max_channel_delta': outside_max}


def masked_tile_ssim(truth, after, tile):
    scores = []
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    for channel in range(3):
        xs = [truth[index][channel] for index in tile]
        ys = [after[index][channel] for index in tile]
        mx, my = fmean(xs), fmean(ys)
        dx, dy = [x - mx for x in xs], [y - my for y in ys]
        numerator = (2 * mx * my + c1) * (2 * fmean(x * y for x, y in zip(dx, dy)) + c2)
        denominator = (mx * mx + my * my + c1) * (
            fmean(x * x for x in dx) + fmean(y * y for y in dy) + c2)
        scores.append(numerator / denominator)
    return fmean(scores)


CSS = """
:root{color-scheme:dark;font:15px system-ui,sans-serif;background:#14171c;color:#edf0f4}
body{margin:0 auto;padding:24px;max-width:1500px} h1,h2,h3{line-height:1.1}
p,figcaption,summary{line-height:1.45} a{color:#b5d8ff}
section{margin-block:36px} figure{margin:0} figcaption{margin-block:5px;color:#c4cbd5}
.strip{display:flex;overflow-x:auto;gap:14px;padding-bottom:12px;align-items:start}
.strip>figure{flex:0 0 min(290px,80vw)} .strip img{display:block;width:100%;height:auto;background:#0a0b0e}
.card,details{border:1px solid #3b444f;border-radius:8px;background:#1d222a;padding:12px;margin-block:10px}
.card{min-height:140px} .card p{margin:6px 0}
.contact>figure{flex:0 0 clamp(150px,15vw,216px);box-sizing:border-box}
summary{cursor:pointer;font-weight:600} .zoom{margin-block:14px}
.zoom figure{flex:0 0 auto} .zoom img{width:auto;max-width:none;image-rendering:pixelated}
.zoom img.double{width:calc(2 * var(--w))}
.compare{position:relative;width:min(100%,640px);margin:12px 0}
.compare img{display:block;width:100%}.compare img.after{position:absolute;inset:0;clip-path:inset(0 0 0 var(--split,50%))}
input[type=range]{width:min(100%,640px)} pre{white-space:pre-wrap;overflow-wrap:anywhere}
table{border-collapse:collapse;width:100%;margin-block:12px} th,td{text-align:left;padding:6px;border-bottom:1px solid #3b444f}
"""

JS = """
const assets = JSON.parse(document.getElementById('assets').textContent);
for (const img of document.querySelectorAll('img[data-asset]')) img.src = assets[img.dataset.asset];
for (const slider of document.querySelectorAll('input[type=range]')) {
  const compare = slider.parentElement.querySelector('.compare');
  const update = () => compare.style.setProperty('--split', slider.value + '%');
  slider.addEventListener('input', update);
  update();
}
for (const button of document.querySelectorAll('.zoom button')) {
  button.addEventListener('click', () => {
    const enabled = button.getAttribute('aria-pressed') !== 'true';
    button.setAttribute('aria-pressed', enabled);
    button.textContent = enabled ? 'Show at 1×' : 'Show at 2×';
    for (const img of button.parentElement.querySelectorAll('img')) img.classList.toggle('double', enabled);
  });
}
"""


def image_asset(assets, image, label):
    stream = BytesIO()
    image.save(stream, format='PNG')
    data = stream.getvalue()
    key = hashlib.sha256(data).hexdigest()
    if key not in assets:
        assets[key] = 'data:image/png;base64,' + b64encode(data).decode('ascii')
    return f'<img data-asset="{key}" alt="{escape(label)}" style="--w:{image.width}px">'


def figure(asset, image, label):
    return f'<figure>{asset(image, label)}<figcaption>{escape(label)}</figcaption></figure>'


def read_image(path):
    with Image.open(path) as image:
        return image.copy()


def repair_crop(image, component, margin):
    left, top, right, bottom = component
    return image.crop((max(0, left - margin), max(0, top - margin),
                       min(image.width, right + margin), min(image.height, bottom + margin)))


def formatted(value):
    return f'{value:.3f}' if isinstance(value, float) else '—' if value is None else str(value)


def backend_execution_seconds(request):
    messages = request.get('history', {}).get('status', {}).get('messages', [])
    times = {name: event.get('timestamp') for name, event in messages
             if name in ('execution_start', 'execution_success')}
    start, end = times.get('execution_start'), times.get('execution_success')
    return (end - start) / 1000 if start is not None and end is not None else None


def metric_table(metrics, initial):
    names = {'mae': 'Masked MAE', 'psnr_db': 'Masked PSNR (dB)', 'ssim': 'Masked tile SSIM',
             'boundary_mae': 'Boundary gradient MAE', 'outside_changed_pixels': 'Unmasked pixels changed',
             'outside_max_channel_delta': 'Max unmasked channel difference'}
    rows = ''.join(f'<tr><th>{label}</th><td>{formatted(initial[key])}</td>'
                   f'<td>{formatted(metrics[key])}</td></tr>' for key, label in names.items())
    return ('<table><thead><tr><th>Quality metric</th><th>Damaged</th>'
            '<th>Repaired</th></tr></thead><tbody>' + rows + '</tbody></table>')


def job_label(case):
    v = case['values']
    label = f"{case['label']} · " if 'label' in case else ''
    return (f"{label}{v['regional_min_edge'] or 'Native'} px · context {v['context_padding']} · "
            f"feather {v['feather_radius']} · denoise {v['strength']} · {v['steps']} steps · CFG {v['cfg']}")


def case_details(asset, case, attempt, metadata, images, plan_image, initial, output, metrics):
    reference, damaged, mask = images
    label = job_label(case)
    status = attempt.get('status', 'planned')
    head = f'<details id="{case["id"]}"><summary>{escape(label)} · {escape(status)}</summary>'
    dimensions = ' + '.join(f'{r["width"]}×{r["height"]}' for r in case['plan']['regions']) or 'none'
    head += f'<p>{dimensions} canvas · {case["plan"]["estimated_inference_pixels"]:,} estimated pixels</p>'
    detail = figure(asset, plan_image, 'Planned inference crops')
    if not metadata:
        return head + detail + '</details>'
    timing = metadata.get('elapsed_seconds')
    req_times = ', '.join(formatted(r.get('elapsed_seconds')) for r in metadata.get('requests', []))
    cache = metadata.get('mask_cache', {}).get('status', '—')
    verified = metadata.get('outside_mask_verified') is True
    head += (f'<p>Job wall time {formatted(timing)} s ({escape(attempt.get("timing", ""))}). '
             f'Request wall time {req_times or "—"} s. Cache {escape(cache)}. '
             f'Outside-mask verification {"passed" if verified else "unverified"}.</p>')
    memory = attempt.get('memory')
    if memory:
        head += (f'<p>Peak backend RSS {formatted(memory["peak_backend_rss_mib"])} MiB. '
                 f'Lowest system memory-free reading {formatted(memory["minimum_system_free_pct"])}%. '
                 f'Swap start / peak / end {formatted(memory["swap_start_mib"])} / '
                 f'{formatted(memory["swap_peak_mib"])} / {formatted(memory["swap_end_mib"])} MiB.</p>')
    backend = attempt.get('backend_timing')
    if backend:
        execution = ', '.join(formatted(backend_execution_seconds(r))
                              for r in metadata.get('requests', [])) or '—'
        setup = ', '.join(map(formatted, backend['backend_prompt_setup_seconds'])) or '—'
        loads = ', '.join(map(formatted, backend['logged_weight_load_seconds'])) or '—'
        head += (f'<p>Backend execution {execution} s. Setup through first sampling progress {setup} s. '
                 f'Logged weight load events {loads} s.</p>')
    identities = metadata.get('model_components', case.get('model_components'))
    if identities:
        head += f'<h4>Model components</h4><pre>{escape(yaml.safe_dump(identities, sort_keys=False))}</pre>'
    settings = metadata.get('parameters', case['settings'])
    settings = {**case['settings'], **settings}
    head += f'<pre>{escape(yaml.safe_dump(settings, sort_keys=False))}</pre>'
    if output is None:
        return head + f'<p>{escape(attempt.get("error", ""))}</p>' + detail + '</details>'
    delta = ImageChops.difference(reference, output).point(lambda value: min(value * 3, 255))
    delta = Image.composite(delta, Image.new('RGB', mask.size), mask)
    crops = []
    for index, component in enumerate(case['plan']['component_boxes'], 1):
        crops.append(f'<div class="zoom"><h4>Repair {index}</h4><button type="button" aria-pressed="false">'
                     'Show at 2×</button><div class="strip">' +
                     ''.join(figure(asset, repair_crop(image, component, 14), title) for image, title in
                             ((reference, 'Ground truth'), (damaged, 'Before'), (output, 'After'),
                              (delta, 'Difference ×3'))) + '</div></div>')
    comparisons = (f'<div><div class="compare">{asset(damaged, "Damaged input")}'
                   f'{asset(output, "Repaired output").replace("<img ", "<img class=after ", 1)}</div>'
                   '<label>Damaged on the left · Repaired on the right<br>'
                   '<input aria-label="Before and after divider" type="range" min="0" max="100" value="50"></label></div>')
    inference = ''.join(figure(asset, damaged.crop(tuple(r['crop'])), f"{r['id']} source crop")
                        for r in case['plan']['regions'])
    return (head + f'<div class="strip">{detail}{inference}</div>' + comparisons + metric_table(metrics, initial)
            + ''.join(crops) + '</details>')


def generate_report(directory, project, manifest):
    assets = {}
    asset = partial(image_asset, assets)
    results = manifest['results']
    paired = manifest['mode'] == 'paired'
    fixtures = list(dict.fromkeys(case['fixture'] for case in manifest['cases']))
    sections = []
    for fixture in fixtures:
        cases = [case for case in manifest['cases'] if case['fixture'] == fixture]
        paths = cases[0]['fixtures']
        images = tuple(read_image(directory / paths[kind]) for kind in ('reference', 'damaged', 'mask'))
        reference, damaged, mask = images
        initial = quality_metrics(reference, damaged, damaged, mask)
        overlay = mask_preview(damaged, mask)
        overview = ''.join(figure(asset, image, text) for image, text in
                           ((reference, 'Undamaged reference'), (damaged, 'Damaged input'),
                            (overlay, 'Approved mask overlay')))
        cards, details, measurements, outputs = {}, [], [], {}
        components = connected_components(mask)
        reference_crop = repair_crop(reference, components[0].box, 24) if components else reference
        reference_card = ('<figure class="card">' + asset(reference_crop, 'Ground truth') +
                          '<figcaption>Ground truth</figcaption></figure>')
        for case in cases:
            attempts = results.get(case['id'], [])
            attempt = (attempts or [{}])[-1]
            job = project / attempt['job'] if attempt.get('job') else None
            regions = [Region(r['crop'], r['component_ids'], InferencePlan(r['width'], r['height'], r['content_box']))
                       for r in case['plan']['regions']]
            plan_image = draw_plan(overlay, mask, components, regions)
            metadata = yaml.safe_load((job / 'job.yaml').read_text()) if job and (job / 'job.yaml').is_file() else {}
            output_path = job / 'image-000.png' if job else None
            completed = attempt.get('status') == 'completed' and output_path and output_path.is_file()
            output = read_image(output_path) if completed else None
            if output is not None:
                outputs[case['id']] = output
            metrics = quality_metrics(reference, damaged, output, mask) if output is not None else {}
            preview = output if output is not None else plan_image
            if components:
                preview = repair_crop(preview, components[0].box, 24)
            status = escape(attempt.get('status', 'planned'))
            link = f'#{case["id"]}'
            cards[case['id']] = ('<figure class="card">' + asset(preview, job_label(case)) +
                                 f'<figcaption><a href="{link}" onclick="document.querySelector(this.hash).open=true">'
                                 f'{escape(job_label(case))}</a><br>{status}</figcaption></figure>')
            details.append(case_details(asset, case, attempt, metadata, images, plan_image, initial, output, metrics))
            dims = ' + '.join(f'{r.canvas.width}×{r.canvas.height}' for r in regions)
            memory = attempt.get('memory', {})
            resource_columns = ''
            if paired:
                start, peak = memory.get('swap_start_mib'), memory.get('swap_peak_mib')
                swap_growth = peak - start if start is not None and peak is not None else None
                resource_columns = (f'<td>{formatted(memory.get("peak_backend_rss_mib"))}</td>'
                                    f'<td>{formatted(memory.get("minimum_system_free_pct"))}</td>'
                                    f'<td>{formatted(swap_growth)}</td>')
            measurements.append(
                f'<tr><th>{escape(job_label(case))}</th><td>{status}</td><td>{dims}</td>'
                f'<td>{formatted(metadata.get("elapsed_seconds"))} {escape(attempt.get("timing", ""))}</td>'
                f'<td>{escape(metadata.get("mask_cache", {}).get("status", "—"))}</td>'
                f'<td>{"Passed" if metadata.get("outside_mask_verified") else "—"}</td>'
                f'{resource_columns}</tr>')
            if len(attempts) > 1:
                history = '; '.join(item['status'] + (': ' + item['error'] if item.get('error') else '')
                                    for item in attempts[:-1])
                details.append(f'<p>Earlier attempts for {case["id"]}: {escape(history)}</p>')
        strips = []
        titles = {'regional_min_edge': 'Resolution', 'context_padding': 'Context',
                  'feather_radius': 'Feathering', 'strength': 'Denoising', 'steps': 'Steps', 'cfg': 'CFG'}
        if paired:
            titles = {case['stage']: (f'{case["values"]["regional_min_edge"]} px cold-start repeat'
                                     if case['stage'].startswith('cold') else
                                     f'{case["values"]["regional_min_edge"]} px matched workflow comparison')
                      for case in cases}
        for stage, title in titles.items():
            matching = [case for case in cases if case['stage'] == stage]
            if matching:
                subjects = matching if paired else sorted(
                    [cases[0], *matching], key=lambda case: case['values'][stage])
                gallery = reference_card + ''.join(cards[case['id']] for case in subjects)
                strips.append(f'<h3>{title} contact sheet</h3><div class="strip contact">{gallery}</div>')
                if paired and all(case['id'] in outputs for case in subjects):
                    strips.append(paired_repairs(asset, reference, damaged, mask, components, subjects, outputs))
        if not strips:
            strips.append('<h3>Baseline contact sheet</h3>'
                          f'<div class="strip contact">{reference_card}{cards[cases[0]["id"]]}</div>')
        resource_columns = ('<th>Peak RSS (MiB)</th><th>Min free (%)</th><th>Max swap rise (MiB)</th>'
                            if paired else '')
        measurements = ('<h3>Execution</h3><table><thead><tr><th>Setting</th><th>Status</th>'
                        '<th>Canvases</th><th>Job wall time (s)</th><th>Cache</th><th>Outside-mask check</th>'
                        f'{resource_columns}</tr></thead><tbody>{"".join(measurements)}</tbody></table>')
        sections.append(f'<section><h2>{escape(fixture.title())}</h2><div class="strip">{overview}</div>'
                        f'{"".join(strips)}{measurements}{"".join(details)}</section>')
    start = ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
             'content="width=device-width, initial-scale=1"><title>Regional repair benchmark</title>'
             f'<style>{CSS}</style><body><h1>Regional repair benchmark</h1>'
             f'<p>{escape(manifest["profile"])} · {escape(manifest["model"])} · {escape(manifest["mode"])}'
             '</p><p>Contact sheets show the first repair at the same crop and scale for each setting. '
             'Open a setting for all repairs, planned crops, source-pixel crops at 1× or 2×, and a before/after slider. '
             'Difference maps show absolute RGB error against ground truth inside the mask, amplified 3×. '
             'Use the visuals to judge continuity and texture. Metrics measure pixel agreement.</p>'
             '<p>Boundary error measures RGB gradient error across approved/unapproved neighbor pairs. '
             'SSIM averages populated 8×8 tiles using only approved pixels. Request wall time includes transfer, '
             'queueing and backend execution. The first request may include checkpoint load.</p>')
    if manifest['mode'] == 'paired':
        start += ('<p>Backend RSS is sampled resident process memory. The system-free percentage comes '
                  'from macOS memory_pressure. Backend setup includes loading, encoding and other '
                  'work through the first recorded sampling progress. Weight load times cover individual '
                  'events logged by ComfyUI.</p>')
        observations = manifest.get('observations', [])
        if observations:
            start += ('<section><h2>Visual review</h2><ul>' +
                      ''.join(f'<li>{escape(observation)}</li>' for observation in observations) +
                      '</ul></section>')
    path = directory / 'report.html'
    temporary = directory / 'report.html.tmp'
    temporary.write_text(start + ''.join(sections) + '<script type="application/json" id="assets">' +
                         json.dumps(assets, separators=(',', ':')) + f'</script><script>{JS}</script></body></html>',
                         encoding='utf-8')
    temporary.replace(path)
    return path


def paired_repairs(asset, reference, damaged, mask, components, cases, outputs):
    pairs = [(outputs[case['id']], case['label']) for case in cases]
    full = ''.join(figure(asset, image, label) for image, label in
                   [(reference, 'Ground truth'), (damaged, 'Damaged'), *pairs])
    repairs = [f'<details><summary>Full-frame outputs</summary><div class="strip">{full}</div></details>']
    for index, component in enumerate(components, 1):
        images = [(reference, 'Ground truth'), (damaged, 'Damaged'), *pairs]
        for output, label in pairs:
            delta = ImageChops.difference(reference, output).point(lambda value: min(value * 3, 255))
            images.append((Image.composite(delta, Image.new('RGB', mask.size), mask), f'{label} error ×3'))
        gallery = ''.join(figure(asset, repair_crop(image, component.box, 14), label)
                          for image, label in images)
        repairs.append(f'<div class="zoom"><h4>Repair {index} · edge and geometry</h4>'
                       '<button type="button" aria-pressed="false">Show at 2×</button>'
                       f'<div class="strip">{gallery}</div></div>')
    return ''.join(repairs)
