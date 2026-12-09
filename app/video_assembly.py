"""Strict assembly planning, FFmpeg verification, and immutable local publications."""
import hashlib
import json
import re
import shutil
import uuid
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from . import assembly_media as media
from .jobs import now
from .mask_cache import normalized_json
from .video_manifest import atomic_bytes
from .video_media import digest, frame_inventory
from .video_repair import inspect, project_file
from .video_work import extraction_layout, valid_frame, valid_snapshot

EXTENSIONS = {'preview': 'mp4', 'master': 'mkv', 'comparison': 'mp4'}
H264_PRESETS = ('ultrafast', 'superfast', 'veryfast', 'faster', 'fast', 'medium', 'slow',
                'slower', 'veryslow', 'placebo')
COPY_MP4_AUDIO = {'aac', 'mp3', 'alac', 'ac3', 'eac3'}
TEXT_SUBTITLES = {'subrip', 'srt', 'ass', 'ssa', 'webvtt', 'text', 'mov_text'}


@dataclass(frozen=True)
class Frame:
    index: int
    pts: Fraction
    duration: Fraction
    original: Path
    original_sha256: str
    selected: Path
    selected_sha256: str
    state: str
    mask: Path = None
    mask_sha256: str = None
    substitution: str = None
    variant_receipt: str = None
    variant_receipt_sha256: str = None

    def receipt(self):
        result = {**asdict(self), 'pts': str(self.pts), 'duration': str(self.duration),
                  'original': str(self.original), 'selected': str(self.selected),
                  'mask': str(self.mask) if self.mask else None}
        if self.variant_receipt is None:
            del result['variant_receipt'], result['variant_receipt_sha256']
        return result


@dataclass(frozen=True)
class Assembly:
    source: Path
    source_sha256: str
    stream: dict
    tracks: list
    frames: list
    origin: Fraction
    dimensions: tuple
    pixel_format: str
    settings: dict
    duration_basis: str

    def receipt(self):
        return {**asdict(self), 'source': str(self.source), 'origin': str(self.origin),
                'frames': [frame.receipt() for frame in self.frames]}

    @classmethod
    def from_receipt(cls, value):
        frames = [Frame(**{**row, 'pts': Fraction(row['pts']), 'duration': Fraction(row['duration']),
                           'original': Path(row['original']), 'selected': Path(row['selected']),
                           'mask': Path(row['mask']) if row['mask'] else None}) for row in value['frames']]
        return cls(**{**value, 'frames': frames, 'source': Path(value['source']),
                      'origin': Fraction(value['origin']), 'dimensions': tuple(value['dimensions'])})


def parse_time(value):
    if value in (None, 'N/A'):
        return None
    text = str(value)
    if ':' in text:
        hours, minutes, second = text.split(':')
        return 3600 * int(hours) + 60 * int(minutes) + Fraction(second)
    return Fraction(text)


def stream_start(stream):
    if stream.get('start_pts') not in (None, 'N/A'):
        return int(stream['start_pts']) * Fraction(stream['time_base'])
    return parse_time(stream.get('start_time'))


def mp4_audio_trim(source, stream):
    duration = parse_time(stream.get('duration'))
    start = stream_start(stream)
    if duration is None or start is None:
        return None
    base = Fraction(stream['time_base'])
    packets = media.packets(source, stream['index'])
    if not packets:
        return None
    priming = any(int(value) != 0 for packet in packets for key, value in packet.items()
                  if key.endswith((':skip_samples', ':discard_padding')))
    nominal = max((packet_duration(packet, base) or 0 for packet in packets), default=0)
    cropped_tail = (packet_duration(packets[-1], base) or nominal) < nominal
    return round(duration * int(stream['sample_rate'])) if priming or cropped_tail else None


def streams_for(source, source_info, settings, video_index):
    tracks, indices = [], {}
    profile = settings['profile']
    audio = settings['audio']
    mp4_origin = 'mp4' in source_info['format']['format_name'].split(',')
    for stream in source_info['streams']:
        if stream['index'] == video_index:
            continue
        kind = stream.get('codec_type', 'unknown')
        codec = stream.get('codec_name', 'unknown')
        trim_samples = (mp4_audio_trim(source, stream) if profile == 'master' and mp4_origin
                        and kind == 'audio' and codec in {'aac', 'mp3'} and audio != 'omit' else None)
        used_audio = any(track['type'] == 'audio' and track['action'] != 'omitted' for track in tracks)
        if kind == 'audio' and audio == 'omit':
            action, output, reason = 'omitted', None, 'Audio was explicitly disabled'
        elif kind == 'audio' and profile == 'comparison' and used_audio:
            action, output, reason = 'omitted', None, 'Comparison uses one audio track'
        elif trim_samples is not None:
            if audio == 'copy':
                raise ValueError(f'Audio stream {stream["index"]} has MP4 gapless trim. Use --audio auto to preserve '
                                 'decoded samples as PCM in the Matroska master.')
            action, output, reason = 'transcoded', 'pcm_f32le', 'Preserve decoded audio and MP4 gapless trim'
        elif kind == 'audio' and (audio == 'aac' or (profile != 'master' and audio == 'auto'
                                                    and codec not in COPY_MP4_AUDIO)):
            action, output, reason = 'transcoded', 'aac', 'AAC playback compatibility'
        elif kind == 'audio' and profile != 'master' and codec not in COPY_MP4_AUDIO:
            raise ValueError(f'MP4 audio codec {codec} requires --audio auto, aac, or omit')
        elif kind == 'audio':
            action, output, reason = 'copied', codec, None
        elif kind == 'subtitle' and profile == 'master':
            action, output, reason = 'copied', codec, None
        elif kind == 'subtitle' and profile == 'preview' and codec in TEXT_SUBTITLES:
            action, output, reason = ('copied' if codec == 'mov_text' else 'transcoded'), 'mov_text', None
        elif kind == 'subtitle' and profile == 'comparison':
            action, output, reason = 'omitted', None, 'Comparison is a video and audio diagnostic'
        else:
            action, output, reason = 'omitted', None, f'{kind} codec {codec} is outside the selected output profile'
        track = {'source_index': stream['index'], 'type': kind, 'source_codec': codec, 'action': action,
                 'output_codec': output, 'reason': reason, 'language': stream.get('tags', {}).get('language'),
                 'dispositions': [key for key, flag in stream.get('disposition', {}).items() if flag]}
        if trim_samples is not None:
            track['trim_samples'] = trim_samples
        if action != 'omitted':
            track['output_type_index'] = indices.get(kind, 0)
            indices[kind] = track['output_type_index'] + 1
        tracks.append(track)
    return tracks


def frame_paths(manifest, row, settings, repair_key):
    reason = variant_receipt = variant_sha = None
    state = row['repair_status']
    if row['extraction_status'] != 'extracted' or not valid_frame(manifest, row):
        raise ValueError(f'{row["frame_id"]}: original extracted PNG is missing or corrupt')
    original = manifest.artifact(row['frame_path'])
    selected, selected_sha = original, row['frame_sha256']
    if state in ('completed', 'skipped'):
        state, message = inspect(manifest, row)
        reason = message if state not in ('completed', 'skipped') else None
    if state == 'completed':
        attempt = manifest.db.execute('SELECT * FROM repair_attempts WHERE id=?',
                                      (row['repair_attempt_id'],)).fetchone()
        if row['repair_key'] != repair_key:
            state, reason = 'stale', 'Repair settings differ from the current intended repair settings'
        elif (attempt is None or attempt['state'] != 'completed'
              or attempt['repair_key'] != row['repair_key'] or attempt['frame_sha256'] != row['frame_sha256']
              or attempt['mask_sha256'] != row['mask_sha256']
              or attempt['analysis_identity'] != row['analysis_identity']
              or attempt['output_path'] != row['output_path'] or attempt['output_sha256'] != row['output_sha256']):
            state, reason = 'stale', 'Repair attempt no longer matches the current approval or output identity'
        else:
            selected, selected_sha = project_file(manifest, row['output_path']), row['output_sha256']
            if settings.get('variant'):
                from .postprocess import read_job, verify_variant

                try:
                    inputs = read_job(selected.parent, selected_sha)
                    if (inputs.hashes['source_sha256'] != row['frame_sha256']
                            or inputs.approved_snapshot_sha256 != row['mask_sha256']
                            or inputs.hashes['mask_sha256'] != row['mask_sha256']):
                        raise ValueError('Variant source or mask disagrees with the verified frame')
                    result, output, receipt = verify_variant(inputs, settings['variant'])
                    context = result.get('context')
                    if context:
                        target = context['target']
                        if (context['video_sha256'] != manifest.metadata['sha256']
                                or target['frame_index'] != row['frame_index']
                                or target['analysis_identity'] != row['analysis_identity']
                                or target['pts'] != str(row['pts'] * manifest.time_base)):
                            raise ValueError('Temporal variant belongs to another frame or approval')
                        for neighbor in context['neighbors']:
                            current = next(manifest.rows({'kind': 'frame', 'start': neighbor['frame_index']}), None)
                            if (current is None or current['frame_sha256'] != neighbor['frame_sha256']
                                    or current['mask_sha256'] != neighbor['mask_sha256']
                                    or current['analysis_identity'] != neighbor['analysis_identity']
                                    or str(current['pts'] * manifest.time_base) != neighbor['pts']):
                                raise ValueError('Temporal variant neighbor no longer matches the manifest')
                    variant_sha, variant_receipt = digest(receipt), str(receipt)
                    selected, selected_sha = output, result['output_sha256']
                except (OSError, ValueError, TypeError, KeyError) as error:
                    state, reason = 'variant-unavailable', str(error)
                    selected, selected_sha = original, row['frame_sha256']
    if state not in ('completed', 'skipped'):
        reason = reason or row['repair_error'] or row['analysis_error'] or f'Repair state is {state}'
        if not settings['partial']:
            raise ValueError(f'{row["frame_id"]}: {state}: {reason}. Resolve it or use --partial-preview.')
    mask = None
    if settings['profile'] == 'comparison' and (settings['masks'] or settings['magnify']):
        if row['analysis_status'] in ('valid', 'review_required') and valid_snapshot(manifest, row):
            mask = manifest.artifact(row['mask_path'])
    return original, selected, selected_sha, state, reason, mask, variant_receipt, variant_sha


def final_duration(rows, stream, base):
    last = rows[-1]
    if last['duration_ticks'] and last['duration_ticks'] > 0:
        return last['duration_ticks'] * base, 'recorded final-frame duration'
    duration = parse_time(stream.get('duration'))
    start = stream_start(stream)
    end = start + duration if duration is not None and start is not None else parse_time(
        stream.get('tags', {}).get('DURATION'))
    if end is not None and end > last['pts'] * base:
        return end - last['pts'] * base, 'video stream endpoint'
    raise ValueError('Final frame duration is missing and no reliable video stream endpoint exists')


def comparison_crop(frames, dimensions, magnify):
    width, height = dimensions
    if not magnify:
        return 0, 0, width, height
    from PIL import Image
    boxes = []
    for frame in frames:
        if frame.mask:
            with Image.open(frame.mask) as mask:
                box = mask.convert('L').getbbox()
            if box:
                boxes.append(box)
    if not boxes:
        raise ValueError('Magnification requires a nonempty verified mask')
    left = max(0, min(box[0] for box in boxes) - 12)
    top = max(0, min(box[1] for box in boxes) - 12)
    right = min(width, max(box[2] for box in boxes) + 12)
    bottom = min(height, max(box[3] for box in boxes) + 12)
    if (bottom - top) % 2:
        if top:
            top -= 1
        elif bottom < height:
            bottom += 1
        else:
            bottom -= 1
    return left, top, right, bottom


def build_assembly(manifest, source, settings, *, original_only=False):
    rows = list(manifest.rows())
    if not rows:
        raise ValueError('Video manifest has no frames')
    if any(right['pts'] <= left['pts'] for left, right in zip(rows, rows[1:])):
        raise ValueError('Assembly requires unique increasing presentation timestamps')
    dimensions = rows[0]['width'], rows[0]['height']
    if any((row['width'], row['height']) != dimensions for row in rows):
        raise ValueError('Assembly requires stable coded dimensions')
    metadata = manifest.metadata
    info = media.media_info(source)
    stream = next(s for s in info['streams'] if s['index'] == metadata['video']['index'])
    tracks = streams_for(source, info, settings, stream['index'])
    by_index = {stream['index']: stream for stream in info['streams']}
    layout = extraction_layout(manifest)
    if media.flipped(stream):
        raise ValueError('Display matrices containing a reflection are unsupported')
    profile = settings['profile']
    if profile == 'preview' and any(axis % 2 for axis in dimensions):
        raise ValueError('H.264 4:2:0 preview requires even dimensions. Use the lossless master.')
    if profile == 'comparison' and (media.rotation(stream) or stream.get('sample_aspect_ratio')
                                   not in (None, 'N/A', '0:1', '1:1')):
        raise ValueError('Comparison requires unrotated square pixels. Ordinary profiles preserve display metadata.')
    if profile != 'master' and (layout['bit_depth'] > 8 or layout['channels'] != 3
                                or stream.get('color_transfer') in ('smpte2084', 'arib-std-b67')):
        raise ValueError('H.264 previews require 8-bit SDR RGB frames without alpha. Use the lossless master.')
    base = manifest.time_base
    final, basis = final_duration(rows, stream, base)
    repair_key = None if original_only else (manifest.setting('last_repair') or {}).get('key')
    frames = []
    for index, row in enumerate(rows):
        if row['frame_index'] != index:
            raise ValueError('Frame manifest contains a missing frame index')
        if original_only:
            if row['extraction_status'] != 'extracted' or not valid_frame(manifest, row):
                raise ValueError(f'{row["frame_id"]}: original extracted PNG is missing or corrupt')
            original = selected = manifest.artifact(row['frame_path'])
            selected_sha = row['frame_sha256']
            state, reason, mask, variant, variant_sha = 'skipped', None, None, None, None
        else:
            original, selected, selected_sha, state, reason, mask, variant, variant_sha = frame_paths(
                manifest, row, settings, repair_key)
        duration = (row['duration_ticks'] * base if row['duration_ticks'] and row['duration_ticks'] > 0
                    else (rows[index+1]['pts'] - row['pts']) * base if index + 1 < len(rows) else final)
        frames.append(Frame(index, row['pts'] * base, duration, original, row['frame_sha256'],
                            selected, selected_sha, state, mask, row['mask_sha256'] if mask else None, reason,
                            variant, variant_sha))
    starts = [stream_start(by_index[track['source_index']]) for track in tracks if track['action'] != 'omitted']
    origin = min([frames[0].pts, *(start for start in starts if start is not None)])
    if profile == 'comparison':
        crop = comparison_crop(frames, dimensions, settings['magnify'])
        settings = {**settings, 'crop': crop}
        banner = 36 if settings['annotate'] else 24
        dimensions = 2 * (crop[2] - crop[0]), crop[3] - crop[1] + banner
        if dimensions[1] <= banner or dimensions[1] % 2:
            raise ValueError('Comparison panel height must be positive and even')
    return Assembly(source, metadata['sha256'], stream, tracks, frames, origin, dimensions,
                    layout['pixel_format'], {**settings, 'repair_key': repair_key}, basis)


def video_interval(packet, base):
    return int(packet['pts']) * base


def packet_duration(packet, base):
    value = packet.get('duration')
    return int(value) * base if value not in (None, 'N/A') else None


def track_result(plan, output, source_stream, actual, track):
    src_base, dst_base = (Fraction(stream['time_base']) for stream in (source_stream, actual))
    if actual['codec_name'] != track['output_codec']:
        raise ValueError(f"Output {track['type']} codec differs from the stream plan")
    copy = track['action'] == 'copied'
    subtitle = track['type'] == 'subtitle'
    source_packets = media.packets(plan.source, source_stream['index'], hashes=copy)
    output_packets = media.packets(output, actual['index'], hashes=copy)
    if subtitle and actual['codec_name'] == 'mov_text':
        output_packets = [p for p in output_packets if int(p['size']) > 2]
        if source_stream['codec_name'] == 'mov_text':
            source_packets = [p for p in source_packets if int(p['size']) > 2]
    if not source_packets or not output_packets:
        raise ValueError(f"Missing packets in source or output {track['type']} stream")
    src_packets = sorted(source_packets, key=lambda packet: int(packet['pts']))
    dst_packets = sorted(output_packets, key=lambda packet: int(packet['pts']))
    expected = video_interval(src_packets[0], src_base) - plan.origin
    emitted = video_interval(dst_packets[0], dst_base)
    allowed = max(src_base, dst_base) + Fraction(1, media.SCALE)
    if not copy and not subtitle:
        # MP4 AAC packets can include priming, represented by a leading negative packet.
        declared_start = stream_start(source_stream)
        expected = (declared_start if declared_start is not None else video_interval(src_packets[0], src_base)) - plan.origin
        emitted = stream_start(actual)
        if emitted is None:
            emitted = video_interval(dst_packets[0], dst_base)
        if actual['codec_name'] == 'aac':
            allowed += Fraction(1024, int(actual['sample_rate']))
    if abs(expected - emitted) > allowed:
        raise ValueError(f"{track['type']} sync error on source stream {source_stream['index']}: "
                         f'{float(emitted - expected):.6f} s')
    def endpoint(packets, base):
        return max(video_interval(packet, base) + (packet_duration(packet, base) or 0) for packet in packets)

    expected_end = endpoint(src_packets, src_base) - plan.origin
    emitted_end = endpoint(dst_packets, dst_base)
    if not copy and not subtitle:
        for source, start in ((source_stream, expected), (actual, emitted)):
            duration = parse_time(source.get('duration'))
            if duration is not None:
                if source is source_stream:
                    expected_end = start + duration
                else:
                    emitted_end = start + duration
    if abs(expected_end - emitted_end) > allowed:
        raise ValueError(f"{track['type']} end time changed on source stream {source_stream['index']}")
    if subtitle and (len(src_packets) != len(dst_packets) or any(
            abs(video_interval(src, src_base) - plan.origin - video_interval(dst, dst_base)) > allowed
            or abs((packet_duration(src, src_base) or 0) - (packet_duration(dst, dst_base) or 0)) > allowed
            for src, dst in zip(src_packets, dst_packets))):
        raise ValueError('Subtitle cue timing changed')
    hashes_equal = ([packet.get('data_hash') for packet in src_packets]
                    == [packet.get('data_hash') for packet in dst_packets]) if copy else None
    if copy and not hashes_equal and (subtitle or track['output_codec'].startswith('pcm_')):
        raise ValueError(f"Copied {track['type']} payload differs")
    verified_samples = None
    if 'trim_samples' in track:
        expected_pcm = media.pcm_checksum(plan.source, source_stream['index'], track['trim_samples'])
        emitted_pcm = media.pcm_checksum(output, actual['index'])
        if (expected_pcm != emitted_pcm
                or emitted_pcm[1] != track['trim_samples'] * int(actual['channels']) * 4):
            raise ValueError('Master PCM samples differ from the decoded gapless audio interval')
        verified_samples = track['trim_samples']
    return {**track, 'output_index': actual['index'], 'start_seconds': str(emitted),
            'end_seconds': str(emitted_end), 'sync_error_seconds': float(emitted - expected),
            'end_error_seconds': float(emitted_end - expected_end), 'packet_payload_match': hashes_equal,
            'decoded_pcm_samples_verified': verified_samples,
            'packets_or_cues': len(dst_packets), 'language_preserved':
                not track['language'] or actual.get('tags', {}).get('language') == track['language'],
            'dispositions_preserved': all(actual.get('disposition', {}).get(flag) for flag in track['dispositions'])}


def verify_output(plan, output, workspace):
    info = media.media_info(output)
    stream = next((item for item in info['streams'] if item['codec_type'] == 'video'), None)
    if stream is None or (stream['width'], stream['height']) != plan.dimensions:
        raise ValueError('Output dimensions differ from the assembly plan')
    expected_rotation = 0 if plan.settings['profile'] == 'comparison' else media.rotation(plan.stream)
    if (media.rotation(stream) - expected_rotation) % 360:
        raise ValueError('Output rotation differs from the source display orientation')
    sar = plan.stream.get('sample_aspect_ratio')
    if (plan.settings['profile'] != 'comparison' and sar not in (None, 'N/A', '0:1', '1:1')
            and stream.get('sample_aspect_ratio') != sar):
        raise ValueError('Output sample aspect ratio differs from the source')
    items = media.packets(output, stream['index'])
    if len(items) != len(plan.frames):
        raise ValueError('Output frame count differs from the manifest')
    base = Fraction(stream['time_base'])
    tolerance = base + Fraction(1, media.SCALE)
    actual = [video_interval(item, base) for item in items]
    decoded = list(frame_inventory(output, stream))
    if (len(decoded) != len(items)
            or any(pts * base != time or size != plan.dimensions
                   for (_, pts, _, _, size), time in zip(decoded, actual))):
        raise ValueError('Decoded output frames disagree with the packet timeline or planned dimensions')
    expected = [frame.pts - plan.origin for frame in plan.frames]
    if any(a >= b for a, b in zip(actual, actual[1:])):
        raise ValueError('Output frame presentation order changed')
    errors = [abs(a-b) for a, b in zip(actual, expected)]
    if max(errors) > tolerance:
        raise ValueError('Output frame timestamps differ from the manifest')
    final = packet_duration(items[-1], base)
    # FFprobe 6.1 may omit the last MP4 packet's duration with an edit list.
    # Use the exact video-track endpoint, without changing the tolerance.
    if final is None and plan.settings['profile'] != 'master':
        start, duration = stream.get('start_pts'), stream.get('duration_ts')
        if type(start) is int and type(duration) is int and start * base == actual[0]:
            final = (start + duration) * base - actual[-1]
    if final is None or final <= 0 or abs(final - plan.frames[-1].duration) > tolerance:
        raise ValueError('Output final frame duration differs from the manifest')
    effective = [b-a for a, b in zip(actual, actual[1:])] + [final]
    target = [b-a for a, b in zip(expected, expected[1:])] + [plan.frames[-1].duration]
    if any(abs(a-b) > tolerance for a, b in zip(effective, target)):
        raise ValueError('Output frame playback durations differ from the manifest')
    master = plan.settings['profile'] == 'master'
    if stream['codec_name'] != ('ffv1' if master else 'h264'):
        raise ValueError('Output video codec differs from the profile')
    raw_durations = [packet_duration(item, base) for item in items]
    if master and any(duration is None or abs(duration - frame.duration) > tolerance
                      for duration, frame in zip(raw_durations, plan.frames)):
        raise ValueError('Lossless master packet durations differ from the source')
    source = {item['index']: item for item in media.media_info(plan.source)['streams']}
    emitted = {kind: [item for item in info['streams'] if item['codec_type'] == kind]
               for kind in ('audio', 'subtitle')}
    for kind, streams in emitted.items():
        if len(streams) != sum(track['type'] == kind and track['action'] != 'omitted' for track in plan.tracks):
            raise ValueError(f'Output {kind} stream count differs from plan')
    tracks = [track if track['action'] == 'omitted' else track_result(
        plan, output, source[track['source_index']], emitted[track['type']][track['output_type_index']], track)
        for track in plan.tracks]
    video_end = actual[-1] + final
    overall = parse_time(info['format'].get('duration'))
    estimated_end = max([video_end, *(Fraction(track['end_seconds']) for track in tracks
                                     if track['action'] != 'omitted')])
    format_tolerance = Fraction(1, 1000) + tolerance
    if overall is None or abs(overall - estimated_end) > format_tolerance:
        raise ValueError('Container duration does not match the verified stream endpoints')
    return {'frame_count': len(actual), 'decoded_frames_verified': len(decoded),
            'time_base': str(base), 'pts_ticks': [int(item['pts']) for item in items],
            'playback_duration_ticks': [int(duration / base) for duration in effective],
            'packet_duration_ticks': [int(duration / base) if duration is not None else None
                                      for duration in raw_durations],
            'max_timestamp_error_seconds': float(max(errors)), 'timestamp_tolerance_seconds': float(tolerance),
            'final_frame_seconds': str(final), 'video_duration_seconds': str(video_end - actual[0]),
            'container_duration_seconds': str(overall), 'tracks': tracks,
            'lossless_frames_verified': media.exact_pixels(plan, output, workspace) if master else None}


def file_identity(plan):
    return hashlib.sha256(normalized_json(plan.receipt()).encode()).hexdigest()


def summary(plan):
    first, last = plan.frames[0], plan.frames[-1]
    return {'profile': plan.settings['profile'], 'frames': len(plan.frames), 'dimensions': plan.dimensions,
            'timeline_origin_seconds': str(plan.origin), 'first_video_pts_seconds': str(first.pts - plan.origin),
            'video_duration_seconds': str(last.pts - first.pts + last.duration),
            'final_duration_basis': plan.duration_basis,
            'substitutions': [{'frame_index': frame.index, 'source_pts_seconds': str(frame.pts),
                               'state': frame.state, 'reason': frame.substitution}
                              for frame in plan.frames if frame.substitution],
            'stream_plan': plan.tracks, 'settings': plan.settings}


def storage_estimate(plan, directory):
    width, height = plan.dimensions
    count = len(plan.frames)
    pixel_bytes = {'rgb24': 3, 'rgba': 4, 'rgb48be': 6, 'rgba64be': 8}[plan.pixel_format]
    encoded_proxy = width * height * count * pixel_bytes + plan.source.stat().st_size
    diagnostics = width * 36 * (count if plan.settings['annotate'] else 1) * 3 if plan.settings['profile'] == 'comparison' else 0
    if plan.settings['masks']:
        diagnostics += width * height * 2 * (1 + sum(frame.mask is not None for frame in plan.frames))
    return {'estimate_basis': 'raw frame and source size proxy; encoded size varies with content and settings',
            'estimated_final_bytes': encoded_proxy, 'estimated_peak_working_bytes': encoded_proxy + diagnostics + 1024 * count,
            'available_bytes': shutil.disk_usage(directory).free, 'duplicates_extracted_collection': False}


def name_directory(manifest, name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', name):
        raise ValueError('Assembly name must contain 1–80 letters, digits, underscores or hyphens')
    return manifest.artifact(f'assemblies/{name}')


def read_receipt(manifest, name):
    directory = name_directory(manifest, name)
    current = directory / 'current.json'
    if not current.is_file():
        return None
    generation = json.loads(current.read_text())['generation']
    if not re.fullmatch(r'[0-9a-f]{32}', generation):
        raise ValueError('Invalid assembly generation reference')
    receipt = manifest.artifact(f'assemblies/{name}/{generation}/assembly.json')
    record = json.loads(receipt.read_text())
    output = manifest.artifact(f'assemblies/{name}/{generation}/video.{EXTENSIONS[record["profile"]]}')
    return {**record, 'output': str(output), 'receipt': str(receipt)}


def list_assemblies(manifest):
    directory = manifest.artifact('assemblies')
    records = []
    if not directory.is_dir():
        return records
    for child in sorted(directory.iterdir()):
        if child.is_dir() and not child.name.startswith('.'):
            record = read_receipt(manifest, child.name)
            if record:
                records.append({key: value for key, value in record.items() if key != 'plan'})
    return records


def check_inputs(plan):
    for frame in plan.frames:
        if digest(frame.original) != frame.original_sha256 or (
                frame.selected != frame.original and digest(frame.selected) != frame.selected_sha256):
            raise ValueError(f'Assembly input content changed for frame {frame.index}')
        if frame.variant_receipt and digest(Path(frame.variant_receipt)) != frame.variant_receipt_sha256:
            raise ValueError(f'Assembly variant receipt changed for frame {frame.index}')
        if frame.mask and digest(frame.mask) != frame.mask_sha256:
            raise ValueError(f'Assembly diagnostic mask changed for frame {frame.index}')
    if digest(plan.source) != plan.source_sha256:
        raise ValueError('Original video content changed')


def assemble(manifest, plan, name, *, replace=False):
    directory = name_directory(manifest, name)
    current = read_receipt(manifest, name)
    identity = file_identity(plan)
    if current and current['plan']['settings'].get('variant') != plan.settings.get('variant'):
        raise ValueError('A different variant or baseline owns this assembly name. Choose a new name.')
    if current and not replace:
        if (current['fingerprint'] == identity and Path(current['output']).is_file()
                and digest(Path(current['output'])) == current['output_sha256']):
            return {**current, 'reused': True}
        raise ValueError('A published assembly exists. Use a different name or explicitly pass --replace.')
    directory.mkdir(parents=True, exist_ok=True)
    generation = uuid.uuid4().hex
    profile = plan.settings['profile']
    filename = f'video.{EXTENSIONS[profile]}'
    started = monotonic()
    with TemporaryDirectory(dir=directory, prefix='.assembly-') as work:
        workspace = Path(work)
        stage = workspace / 'publish'
        stage.mkdir()
        output = stage / filename
        encode_started = monotonic()
        media.run(media.encoder_command(plan, workspace, output))
        encode_seconds = monotonic() - encode_started
        measured = verify_output(plan, output, workspace)
        check_inputs(plan)
        record = {'schema': 1, 'generation': generation, 'name': name, 'profile': profile,
                  'created_at': now(), 'fingerprint': identity, 'output_sha256': digest(output),
                  'output_bytes': output.stat().st_size, 'encode_seconds': round(encode_seconds, 3),
                  'elapsed_seconds': round(monotonic() - started, 3), 'verification': measured,
                  'summary': summary(plan), 'plan': plan.receipt()}
        atomic_bytes(stage / 'assembly.json', json.dumps(record, indent=2).encode())
        (workspace / 'duration.bsf').rename(stage / 'duration.bsf')
        stage.rename(directory / generation)
        atomic_bytes(directory / 'current.json', json.dumps({'generation': generation}).encode())
    return {**read_receipt(manifest, name), 'reused': False}


def verify_published(manifest, name):
    record = read_receipt(manifest, name)
    if record is None:
        raise ValueError(f'No published assembly named {name}')
    plan = Assembly.from_receipt(record['plan'])
    if file_identity(plan) != record['fingerprint']:
        raise ValueError('Published assembly plan fingerprint changed')
    metadata = manifest.metadata
    if plan.source != Path(metadata['source']) or plan.source_sha256 != metadata['sha256']:
        raise ValueError('Published assembly does not belong to this video source')
    root = manifest.directory.parent.parent.resolve()
    for frame in plan.frames:
        variant = Path(frame.variant_receipt) if frame.variant_receipt else None
        for path in (frame.original, frame.selected, frame.mask, variant):
            if path is not None and (not path.is_relative_to(root)
                                     or path != project_file(manifest, str(path.relative_to(root)))):
                raise ValueError('Published assembly contains an invalid input reference')
    output = Path(record['output'])
    if digest(output) != record['output_sha256']:
        raise ValueError('Published assembly output hash changed')
    check_inputs(plan)
    with TemporaryDirectory(prefix='video-verification-') as work:
        return {**verify_output(plan, output, Path(work)), 'output_sha256': record['output_sha256'],
                'output': record['output']}
