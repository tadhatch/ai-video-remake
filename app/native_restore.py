"""Authoritative masks, source-space compositing and lossless native restoration."""
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess

from PIL import Image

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


def composite(source, mask, generated, box):
    if not mask.getbbox():
        return source.copy()
    patch = generated.convert('RGB').crop(box).resize(source.size, Image.Resampling.LANCZOS)
    output = Image.composite(patch, source, mask)
    validate_output(source, mask, output)
    return output


def prepare(job, source, stream, mapping, masks, dimensions):
    for name in ('source', 'model-source', 'authoritative-masks', 'conditioning-masks'):
        (job/name).mkdir()
    frames = decode_frames(source, stream['index'], [frame['index'] for frame in mapping])
    for slot, ((index, pixels), (mask, _), frame) in enumerate(zip(frames, masks, mapping)):
        original = read_source(pixels)
        if index != frame['index'] or original.size != mask.size:
            raise ValueError('Decoded source frame disagrees with approved mask')
        filename = f'{slot:03d}.png'
        box = tuple(frame['canvas_box'])
        (job/'source'/filename).write_bytes(pixels)
        mask.save(job/'authoritative-masks'/filename)
        condition(original, dimensions, box).save(job/'model-source'/filename)
        condition(mask, dimensions, box, mask=True).save(job/'conditioning-masks'/filename)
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
            composite(source, mask, generated, tuple(frame['canvas_box'])).save(path)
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
