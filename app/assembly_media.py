"""FFmpeg input lists, muxing, and independent timing and pixel verification."""
import hashlib
import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryFile

from PIL import Image, ImageDraw

SCALE = 1_000_000
MASTER_FORMATS = {'rgb24': 'bgr0', 'rgba': 'bgra', 'rgb48be': 'gbrp16le', 'rgba64be': 'gbrap16le'}


def run(command):
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f'{command[0]} failed: {result.stderr.strip() or result.returncode}')
    return result.stdout


def media_info(path):
    return json.loads(run(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)]))


def packets(path, index, *, hashes=False):
    fields = 'packet=pts,duration,size' + (',data_hash' if hashes else '')
    options = ['-show_data_hash', 'sha256'] if hashes else []
    output = run(['ffprobe', '-v', 'error', '-select_streams', str(index), '-show_packets',
                  *options, '-show_entries', fields, '-of', 'compact=p=0', str(path)])
    rows = []
    for line in output.splitlines():
        row = dict(item.split('=', 1) for item in line.split('|') if '=' in item)
        if 'pts' in row and row['pts'] != 'N/A':
            rows.append(row)
    return rows


def ticks(seconds):
    return round(seconds * SCALE)


def seconds(value):
    sign = '-' if value < 0 else ''
    whole, part = divmod(abs(value), SCALE)
    return f'{sign}{whole}.{part:06d}'


def concat_list(path, sources, pts_us):
    def quote(item):
        name = str(item.resolve())
        if '\n' in name or '\r' in name:
            raise ValueError('FFmpeg input filenames cannot contain line breaks')
        return "'" + name.replace("'", "'\\''") + "'"

    lines = ['ffconcat version 1.0']
    for index, source in enumerate(sources):
        lines.extend((f'file {quote(source)}', f'option framerate {SCALE}'))
        if index + 1 < len(pts_us):
            lines.append(f'duration {seconds(pts_us[index + 1] - pts_us[index])}')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


def duration_expression(durations):
    runs = [(index, duration) for index, duration in enumerate(durations)
            if not index or duration != durations[index - 1]]

    def build(start, end):
        if end - start == 1:
            return str(runs[start][1])
        middle = (start + end) // 2
        return f'if(lt(N\\,{runs[middle][0]})\\,{build(start,middle)}\\,{build(middle,end)})'

    return build(0, len(runs))


def duration_filter_args(command, diagnostic, expression):
    value = f'setts=duration={expression}'
    diagnostic.write_text(value, encoding='utf-8')
    size = len(value.encode('utf-8')) + 1
    # Leave room under Linux's per-argument limit (128 KiB with 4 KiB pages)
    # and account for the shared argv/environment budget on Linux and macOS.
    argument_bytes = sum(len(os.fsencode(arg)) + 17 for arg in command)
    environment_bytes = sum(len(key) + len(item) + 18 for key, item in os.environb.items())
    if size <= 64 * 1024 and size + argument_bytes + environment_bytes + 16384 <= os.sysconf('SC_ARG_MAX'):
        return ['-bsf:v', value]
    # Probe only for oversized expressions. Some builds backport CLI options,
    # so test option recognition rather than guessing from the version string.
    result = subprocess.run([command[0], '-/bsf:v', str(diagnostic), '-version'],
                            capture_output=True, text=True, check=False)
    if result.returncode:
        raise ValueError('Exact video durations exceed the safe FFmpeg command-line budget. '
                         'This FFmpeg build requires file-backed -/bsf:v support for this assembly.')
    return ['-/bsf:v', str(diagnostic)]


def rotation(stream):
    for item in stream.get('side_data_list', []):
        if 'rotation' in item:
            return int(round(float(item['rotation'])))
    return int(round(float(stream.get('tags', {}).get('rotate', 0))))


def flipped(stream):
    for item in stream.get('side_data_list', []):
        matrix = item.get('displaymatrix')
        if matrix:
            rows = [list(map(int, line.split(':', 1)[1].split())) for line in matrix.splitlines() if ':' in line]
            if len(rows) >= 2:
                return rows[0][0] * rows[1][1] - rows[0][1] * rows[1][0] < 0
    return False


def labels(directory, frames, crop, annotate, masks):
    left, top, right, bottom = crop
    width, height = right - left, bottom - top
    banner_files, mask_files = [], []
    banner = directory / 'label.png'
    blank = directory / 'transparent.png'
    if masks:
        Image.new('RGBA', (width, height)).save(blank)
    for index, frame in enumerate(frames):
        if annotate or index == 0:
            if annotate:
                banner = directory / f'label-{index:09d}.png'
            image = Image.new('RGB', (2 * width, 36 if annotate else 24), '#18212b')
            draw = ImageDraw.Draw(image)
            draw.text((5, 5), 'Original', fill='white')
            draw.text((width+5, 5), 'Repaired', fill='white')
            if annotate:
                draw.text((5, 21),
                          f'{frame.index} · {float(frame.pts):.3f} s', fill='white')
            image.save(banner)
        banner_files.append(banner)
        if masks:
            layer = blank
            if frame.mask:
                layer = directory / f'mask-{index:09d}.png'
                with Image.open(frame.mask) as source:
                    alpha = source.convert('L').crop(crop).point(lambda value: round(value * 0.45))
                overlay = Image.new('RGBA', (width, height), '#ff4336')
                overlay.putalpha(alpha)
                overlay.save(layer)
            mask_files.append(layer)
    return banner_files, mask_files


def encoder_command(plan, workspace, output):
    settings = plan.settings
    origin, first = plan.origin, plan.frames[0].pts
    shift = seconds(ticks(first - origin))
    video = plan.stream
    sar = video.get('sample_aspect_ratio', '1:1')
    sar = sar.replace(':', '/') if sar not in ('N/A', '0:1', None) else '1/1'
    ffmpeg = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-copyts']
    pts_us = [ticks(frame.pts - first) for frame in plan.frames]
    if any(right <= left for left, right in zip(pts_us, pts_us[1:])):
        raise ValueError('Frame timestamps collide at FFmpeg microsecond precision')
    lists = [concat_list(workspace / 'selected.ffconcat', [frame.selected for frame in plan.frames], pts_us)]
    crop = settings.get('crop')
    if settings['profile'] == 'comparison':
        lists.append(concat_list(workspace / 'original.ffconcat', [frame.original for frame in plan.frames], pts_us))
        banners, masks = labels(workspace, plan.frames, crop, settings['annotate'], settings['masks'])
        lists.append(concat_list(workspace / 'labels.ffconcat', banners, pts_us))
        if masks:
            lists.append(concat_list(workspace / 'masks.ffconcat', masks, pts_us))
    for index, item in enumerate(lists):
        ffmpeg += ['-itsoffset', shift, '-noautorotate']
        if index == 0 and settings['profile'] != 'comparison' and rotation(video):
            ffmpeg += ['-display_rotation:v:0', str(rotation(video))]
        ffmpeg += ['-f', 'concat', '-safe', '0', '-i', str(item)]
    source_index = len(lists)
    ffmpeg += ['-itsoffset', seconds(ticks(-origin)), '-i', str(plan.source)]
    if settings['profile'] == 'comparison':
        left, top, right, bottom = crop
        cut = f'crop={right-left}:{bottom-top}:{left}:{top},setsar=1'
        filters = [f'[0:v]{cut}[repair]', f'[1:v]{cut}[original]']
        right_panel = 'repair'
        if settings['masks']:
            filters.append('[repair][3:v]overlay=format=rgb:shortest=1[masked]')
            right_panel = 'masked'
        filters += [f'[original][{right_panel}]hstack=inputs=2:shortest=1[panels]',
                    '[2:v][panels]vstack=inputs=2:shortest=1,'
                    'scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p[v]']
        ffmpeg += ['-filter_complex_threads', '1', '-filter_complex', ';'.join(filters), '-map', '[v]']
    else:
        ffmpeg += ['-map', '0:v:0']
        filters = f'setsar={sar}:max=2147483647'
        if settings['profile'] == 'preview':
            filters += ',scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p'
        ffmpeg += ['-vf', filters]
    for track in plan.tracks:
        if track['action'] != 'omitted':
            ffmpeg += ['-map', f"{source_index}:{track['source_index']}"]
    ffmpeg += ['-map_metadata', str(source_index), '-map_chapters', '-1', '-fps_mode', 'passthrough',
               '-enc_time_base:v', f'1:{SCALE}', '-avoid_negative_ts', 'disabled']
    master = settings['profile'] == 'master'
    durations = [max(1, ticks(frame.duration)) for frame in plan.frames]
    expression = duration_expression(durations) if master else str(durations[-1])
    if master:
        ffmpeg += ['-c:v', 'ffv1', '-level:v', '3', '-pix_fmt', MASTER_FORMATS[plan.pixel_format],
                   '-colorspace', 'rgb', '-color_range', 'pc']
    else:
        ffmpeg += ['-c:v', 'libx264', '-bf', '0', '-crf', str(settings['crf']), '-preset', settings['preset'],
                   '-video_track_timescale', str(SCALE), '-movie_timescale', str(SCALE), '-movflags', '+faststart',
                   '-colorspace', 'bt709', '-color_range', 'tv']
    for key, flag in (('color_primaries', '-color_primaries'), ('color_transfer', '-color_trc')):
        if video.get(key) not in (None, 'unknown', 'reserved', 'unspecified'):
            ffmpeg += [flag, video[key]]
    for track in plan.tracks:
        if track['action'] == 'omitted':
            continue
        short = 'a' if track['type'] == 'audio' else 's'
        spec = f"{short}:{track['output_type_index']}"
        ffmpeg += [f'-c:{spec}', 'copy' if track['action'] == 'copied' else track['output_codec']]
        if 'trim_samples' in track:
            ffmpeg += [f'-filter:{spec}', f"atrim=end_sample={track['trim_samples']}"]
        if track['language']:
            ffmpeg += [f'-metadata:s:{spec}', f"language={track['language']}"]
        ffmpeg += [f'-disposition:{spec}', '+'.join(track['dispositions']) or '0']
    command = ffmpeg + [str(output)]
    return ffmpeg + duration_filter_args(command, workspace / 'duration.bsf', expression) + [str(output)]


def exact_pixels(plan, output, workspace):
    inputs = concat_list(workspace / 'verification.ffconcat', [frame.selected for frame in plan.frames],
                         [ticks(frame.pts - plan.frames[0].pts) for frame in plan.frames])
    width, height = plan.dimensions
    pixel_format = plan.pixel_format
    sizes = {'rgb24': 3, 'rgba': 4, 'rgb48be': 6, 'rgba64be': 8}
    length = width * height * sizes[pixel_format]
    prefix = ['ffmpeg', '-nostdin', '-v', 'error', '-noautorotate']
    suffix = ['-map', '0:v:0', '-fps_mode', 'passthrough', '-pix_fmt', pixel_format,
              '-threads:v', '1', '-f', 'rawvideo', 'pipe:1']
    commands = (prefix + ['-f', 'concat', '-safe', '0', '-i', str(inputs)] + suffix,
                prefix + ['-i', str(output)] + suffix)
    with TemporaryFile() as errors, subprocess.Popen(
            commands[0], stdout=subprocess.PIPE, stderr=errors) as expected, subprocess.Popen(
            commands[1], stdout=subprocess.PIPE, stderr=errors) as actual:
        try:
            for frame in plan.frames:
                left, right = expected.stdout.read(length), actual.stdout.read(length)
                if len(left) != length or len(right) != length or left != right:
                    raise ValueError(f'Lossless decoded pixels differ at frame {frame.index}')
            if expected.stdout.read(1) or actual.stdout.read(1) or expected.wait() or actual.wait():
                raise ValueError('Lossless verification decoded an unexpected number of frames')
        finally:
            for process in (expected, actual):
                if process.poll() is None:
                    process.kill()
    return len(plan.frames)


def pcm_checksum(path, stream_index, samples=None):
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-i', str(path), '-map', f'0:{stream_index}']
    if samples is not None:
        command += ['-af', f'atrim=end_sample={samples}']
    command += ['-c:a', 'pcm_f32le', '-f', 'f32le', 'pipe:1']
    checksum = hashlib.sha256()
    size = 0
    with TemporaryFile() as errors, subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=errors) as process:
        try:
            for block in iter(lambda: process.stdout.read(1024 * 1024), b''):
                checksum.update(block)
                size += len(block)
            if process.wait():
                errors.seek(0)
                raise RuntimeError(f'FFmpeg audio verification failed: {errors.read().decode(errors="replace")}')
        finally:
            if process.poll() is None:
                process.kill()
    return checksum.hexdigest(), size
