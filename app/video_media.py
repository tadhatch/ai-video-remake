"""FFprobe inventory and FFmpeg lossless frame decoding."""
import hashlib
import json
import struct
import subprocess
from fractions import Fraction
from itertools import groupby
from tempfile import TemporaryFile


PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def file_stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def source_identity(path):
    stamp = file_stamp(path)
    identity = {'sha256': digest(path), 'size_bytes': stamp[2]}
    check_stamp(path, stamp)
    return identity, stamp


def check_stamp(path, stamp):
    if file_stamp(path) != stamp:
        raise ValueError('Video source changed during the operation')


def probe_video(path):
    identity, stamp = source_identity(path)
    result = subprocess.run(['ffprobe', '-v', 'error', '-show_format', '-show_streams', '-show_pixel_formats',
                             '-of', 'json', str(path)], capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f'FFprobe failed: {result.stderr.strip()}')
    probe = json.loads(result.stdout)
    streams = probe.get('streams', [])
    video = next((item for item in streams if item.get('codec_type') == 'video'
                  and not item.get('disposition', {}).get('attached_pic')), None)
    if video is None:
        raise ValueError('Source has no playable video stream')
    time_base = Fraction(video['time_base'])
    if time_base <= 0:
        raise ValueError('Video stream has an invalid time base')
    pixel = next((entry for entry in probe['pixel_formats'] if entry['name'] == video.get('pix_fmt')), {})
    alpha = bool(pixel.get('flags', {}).get('alpha'))
    deep = any(component.get('bit_depth', 8) > 8 for component in pixel.get('components', []))
    layout = {'pixel_format': ('rgba64be' if deep else 'rgba') if alpha else ('rgb48be' if deep else 'rgb24'),
              'bit_depth': 16 if deep else 8, 'channels': 4 if alpha else 3}
    check_stamp(path, stamp)
    return {'source': str(path), **identity, 'video': video, 'format': probe['format'],
            'extraction_layout': layout,
            'audio': [item for item in streams if item.get('codec_type') == 'audio'],
            'subtitles': [item for item in streams if item.get('codec_type') == 'subtitle']}, stamp


def frame_inventory(path, stream):
    command = ['ffprobe', '-v', 'error', '-select_streams', str(stream['index']),
               '-show_frames', '-show_entries', 'frame=pts,best_effort_timestamp,duration,width,height',
               '-of', 'compact=p=0', str(path)]
    with TemporaryFile() as errors, subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=errors, text=True) as process:
        index = 0
        try:
            for line in process.stdout:
                values = dict(field.split('=', 1) for field in line.strip().split('|') if '=' in field)
                if 'width' not in values or 'height' not in values:
                    continue
                pts = values.get('pts', 'N/A')
                origin = 'pts'
                if pts == 'N/A':
                    pts, origin = values.get('best_effort_timestamp', 'N/A'), 'best_effort_timestamp'
                if pts == 'N/A':
                    raise ValueError(f'Frame {index} has no presentation timestamp in FFprobe')
                duration = values.get('duration', 'N/A')
                yield index, int(pts), origin, int(duration) if duration != 'N/A' else None, (
                    int(values['width']), int(values['height']))
                index += 1
            if process.wait() or not index:
                errors.seek(0)
                detail = errors.read().decode(errors='replace').strip()
                raise RuntimeError(f'FFprobe could not inventory video frames: {detail or "no frames"}')
        finally:
            if process.poll() is None:
                process.kill()


def selection_expression(indices):
    ranges = []
    for _, run in groupby(enumerate(indices), key=lambda pair: pair[1] - pair[0]):
        _, first = next(run)
        last = first
        for _, last in run:
            pass
        ranges.append(f'eq(n,{first})' if first == last else f'between(n,{first},{last})')
    return '+'.join(ranges)


def read_png(stream):
    signature = stream.read(len(PNG_SIGNATURE))
    if not signature:
        return None
    if signature != PNG_SIGNATURE:
        raise ValueError('FFmpeg returned an invalid PNG signature')
    data = bytearray(signature)
    while True:
        header = stream.read(8)
        if len(header) != 8:
            raise ValueError('FFmpeg returned a truncated PNG chunk header')
        length, kind = struct.unpack('>I4s', header)
        chunk = stream.read(length + 4)
        if len(chunk) != length + 4:
            raise ValueError('FFmpeg returned a truncated PNG chunk')
        data.extend(header)
        data.extend(chunk)
        if kind == b'IEND':
            return bytes(data)


def decode_frames(path, stream_index, indices, pixel_format='rgb24'):
    if not indices:
        return
    expression = selection_expression(indices)
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-noautorotate', '-i', str(path),
               '-map', f'0:{stream_index}', '-vf', f"select='{expression}'",
               '-fps_mode', 'passthrough', '-frames:v', str(len(indices)), '-c:v', 'png',
               '-pix_fmt', pixel_format, '-threads:v', '1', '-f', 'image2pipe', 'pipe:1']
    with TemporaryFile() as errors, subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=errors) as process:
        try:
            for index in indices:
                data = read_png(process.stdout)
                if data is None:
                    break
                yield index, data
            else:
                if process.stdout.read(1):
                    raise RuntimeError('FFmpeg returned more frames than requested')
                if process.wait() == 0:
                    return
            process.wait()
            errors.seek(0)
            detail = errors.read().decode(errors='replace').strip()
            raise RuntimeError(f'FFmpeg did not extract all requested frames: {detail or "unexpected end"}')
        finally:
            if process.poll() is None:
                process.kill()
