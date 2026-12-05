"""Authoritative masks, source-space compositing and lossless native restoration."""
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageChops, ImageFilter

from .inpaint import validate_output
from .masks import read_source, validate_mask
from .video_media import decode_frames, frame_inventory, probe_video


def plan_masks(path, mapping, source_sha):
    path = path.resolve(strict=True)
    data = json.loads(path.read_text())
    if data.get('source_sha256') != source_sha or len(data.get('frames', [])) != len(mapping):
        raise ValueError('Mask manifest must match the source hash and selected frame count')
    masks = []
    for entry, frame in zip(data['frames'], mapping):
        if (type(entry.get('index')) is not int or entry['index'] != frame['index']
                or Fraction(entry['pts']) != Fraction(frame['source_pts'])):
            raise ValueError('Mask frame order, index or source timestamp does not match')
        image_path = (path.parent/entry['mask']).resolve(strict=True)
        if not image_path.is_relative_to(path.parent):
            raise ValueError('Mask paths must stay inside the manifest directory')
        pixels = image_path.read_bytes()
        mask = validate_mask(BytesIO(pixels), tuple(frame['source_dimensions']))
        masks.append((mask, {'index': frame['index'], 'pts': frame['source_pts'],
                             'sha256': sha256(pixels).hexdigest(), 'path': str(image_path)}))
    return masks


def expand_mask(mask, radius):
    if not 0 <= radius <= 128:
        raise ValueError('Conditioning expansion must be between 0 and 128 pixels')
    expanded = mask.filter(ImageFilter.MaxFilter(2*radius+1)) if radius and mask.getbbox() else mask.copy()
    if ImageChops.subtract(mask, expanded).getbbox():
        raise ValueError('Expanded conditioning mask lost authorized pixels')
    return expanded


def union_box(masks):
    boxes = [box for mask in masks if (box := mask.getbbox())]
    if boxes:
        return (min(box[0] for box in boxes), min(box[1] for box in boxes),
                max(box[2] for box in boxes), max(box[3] for box in boxes))
    return None


def plan_geometry(masks, source_size, model_size, strategy='full-frame', padding=32, radius=0):
    if not 0 <= padding <= 8192:
        raise ValueError('Context padding must be between 0 and 8192 pixels')
    if strategy not in ('full-frame', 'regional'):
        raise ValueError('Unknown native video strategy')
    if min(model_size) < 16 or any(edge % 16 for edge in model_size):
        raise ValueError('Wan requires positive 16-pixel canvas multiples')
    if any(mask.size != tuple(source_size) for mask in masks):
        raise ValueError('Mask dimensions differ from regional plan')
    expanded = [expand_mask(mask, radius) for mask in masks]
    bounds = union_box(expanded)
    width, height = source_size
    crop, effective, fallback = (0, 0, width, height), strategy, None
    if strategy == 'regional':
        if bounds is None:
            fallback = 'all authoritative masks empty'
        else:
            x0, y0, x1, y1 = bounds
            crop = max(0, x0-padding), max(0, y0-padding), min(width, x1+padding), min(height, y1+padding)
            if crop == (0, 0, width, height):
                fallback = 'context crop covers source frame'
        if fallback:
            effective = 'full-frame'
    size = crop[2]-crop[0], crop[3]-crop[1]
    canvas = canvas_box(size, model_size)
    counts = []
    for mask, enlarged in zip(masks, expanded):
        conditioned = condition(enlarged.crop(crop), model_size, canvas, mask=True)
        counts.append({'authoritative_pixels': mask.histogram()[255], 'expanded_pixels': enlarged.histogram()[255],
                       'expanded_pixels_sha256': sha256(enlarged.tobytes()).hexdigest(),
                       'model_mask_pixels': conditioned.histogram()[255],
                       'model_mask_pixels_sha256': sha256(conditioned.tobytes()).hexdigest()})
    return {'requested_strategy': strategy, 'effective_strategy': effective, 'fallback': fallback,
            'authoritative_union': union_box(masks), 'conditioning_union': bounds, 'crop': crop,
            'crop_dimensions': size, 'canvas_dimensions': model_size, 'canvas_box': canvas,
            'model_pixels_per_source_pixel': ((canvas[2]-canvas[0])/size[0], (canvas[3]-canvas[1])/size[1]),
            'context_padding': padding, 'expansion_radius': radius, 'expansion_method': 'binary square dilation',
            'frames': counts}


def canvas_box(source_size, model_size):
    scale = min(Fraction(target, source) for source, target in zip(source_size, model_size))
    width, height = (max(1, round(edge*scale)) for edge in source_size)
    x, y = (model_size[0]-width)//2, (model_size[1]-height)//2
    return x, y, x+width, y+height


def condition(image, model_size, box, *, mask=False):
    canvas = Image.new('L' if mask else 'RGB', model_size)
    size = box[2]-box[0], box[3]-box[1]
    canvas.paste(image.resize(size, Image.Resampling.NEAREST if mask else Image.Resampling.LANCZOS), box[:2])
    if mask and image.getbbox() and not canvas.getbbox():
        raise ValueError('An approved repair mask vanished at model resolution')
    return canvas


def inverse_region(generated, box, crop):
    size = crop[2]-crop[0], crop[3]-crop[1]
    return generated.convert('RGB').crop(box).resize(size, Image.Resampling.LANCZOS)


def composite(source, mask, generated, box, crop=None):
    if not mask.getbbox():
        return source.copy()
    crop = crop or (0, 0, *source.size)
    candidate = source.copy()
    candidate.paste(inverse_region(generated, box, crop), crop[:2])
    output = Image.composite(candidate, source, mask)
    validate_output(source, mask, output)
    return output


def prepare(job, source, stream, mapping, masks, dimensions, geometry=None):
    for name in ('source', 'model-source', 'authoritative-masks', 'conditioning-masks'):
        (job/name).mkdir()
    frames = decode_frames(source, stream['index'], [frame['index'] for frame in mapping])
    for slot, ((index, pixels), (mask, identity), frame) in enumerate(zip(frames, masks, mapping)):
        original = read_source(pixels)
        if index != frame['index'] or original.size != mask.size:
            raise ValueError('Decoded source frame disagrees with approved mask')
        filename = f'{slot:03d}.png'
        box = tuple(frame['canvas_box'])
        (job/'source'/filename).write_bytes(pixels)
        approved = Path(identity['path']).read_bytes()
        if sha256(approved).hexdigest() != identity['sha256']:
            raise ValueError('Authoritative mask changed during preparation')
        (job/'authoritative-masks'/filename).write_bytes(approved)
        crop = tuple(frame.get('crop', (0, 0, *original.size)))
        expanded = expand_mask(mask, geometry['expansion_radius'] if geometry else 0)
        condition(original.crop(crop), dimensions, box).save(job/'model-source'/filename)
        condition(expanded.crop(crop), dimensions, box, mask=True).save(job/'conditioning-masks'/filename)
    if len(list((job/'source').glob('*.png'))) != len(mapping):
        raise ValueError('Decoded source frame count changed')


def publish_frames(job, staging, mapping, masks, model_frames=None):
    frames = staging/'generated'
    frames.mkdir()
    for index, ((mask, _), frame) in enumerate(zip(masks, mapping)):
        name = f'{index:03d}.png'
        source_path = job/'source'/name
        source = read_source(source_path.read_bytes())
        path = frames/name
        if model_frames is None or not mask.getbbox():
            path.write_bytes(source_path.read_bytes())
        else:
            generated = read_source((model_frames/name).read_bytes())
            composite(source, mask, generated, tuple(frame['canvas_box']), frame.get('crop')).save(path)
            validate_output(source, mask, read_source(path.read_bytes()))
    return frames


def render_clip(frames, output, mapping, time_base, *, lossless=False):
    # MP4 track and movie clocks represent the source-relative PTS exactly.
    ticks = [int(Fraction(frame['source_pts'])/time_base) for frame in mapping]
    pts = [(tick-ticks[0])*time_base.numerator for tick in ticks]
    rate = 1/Fraction(mapping[-1]['source_duration'])
    expression = str(pts[-1])
    for index in reversed(range(len(pts)-1)):
        expression = f'if(eq(N,{index}),{pts[index]},{expression})'
    scale = time_base.denominator
    args = ['ffmpeg', '-nostdin', '-v', 'error', '-framerate', str(rate), '-i', str(frames/'%03d.png'),
            '-vf', f"settb=1/{scale},setpts='{expression}'", '-fps_mode', 'passthrough',
            '-enc_time_base', f'1:{scale}', '-video_track_timescale', str(scale), '-movie_timescale', str(scale),
            '-an', '-bf', '0', '-c:v', 'libx264rgb' if lossless else 'libx264']
    args += ['-crf', '0', '-pix_fmt', 'rgb24'] if lossless else ['-pix_fmt', 'yuv444p']
    subprocess.run([*args, str(output)], check=True, capture_output=True)
    stream = probe_video(output)[0]['video']
    actual = list(frame_inventory(output, stream))
    base = Fraction(stream['time_base'])
    if ([row[1]*base for row in actual] != [value*Fraction(1, scale) for value in pts]
            or [row[3]*base if row[3] else None for row in actual]
            != [Fraction(frame['source_duration']) for frame in mapping]):
        raise ValueError('Published clip timestamp or frame duration changed')
    if lossless:
        for index, pixels in decode_frames(output, stream['index'], list(range(len(mapping)))):
            if read_source(pixels).tobytes() != read_source((frames/f'{index:03d}.png').read_bytes()).tobytes():
                raise ValueError('Lossless clip changed decoded pixels')
