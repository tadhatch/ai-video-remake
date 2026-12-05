"""Assemble and independently verify the existing Phase 3B VFR and moving fixtures."""
import argparse
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from app.config import configuration_directory, projects_directory
from app.jobs import resolve_project
from app.video_manifest import Manifest, atomic_bytes
from app.video_media import digest

FIXTURES = {'phase3b-vfr': ([0, 40, 120, 160, 280, 320], {1, 4}),
            'phase3b-motion': ([0, 80, 160, 280, 360, 520, 600, 680], {2, 5})}


def cli(*args, expect=0):
    command = [sys.executable, '-m', 'app.cli', *map(str, args)]
    process = subprocess.run(command, capture_output=True, text=True,
                             env={**os.environ, 'COMFY_URL': 'http://127.0.0.1:1'})
    if process.returncode != expect:
        raise RuntimeError(process.stderr or process.stdout)
    return json.loads(process.stdout) if expect == 0 and process.stdout.lstrip().startswith('{') else process.stderr


def fixture_snapshot(directory):
    with Manifest.open(directory) as manifest:
        source, _ = manifest.verify_source()
        frames = [dict(row) for row in manifest.rows()]
        receipts = [dict(row) for row in manifest.db.execute('SELECT * FROM repair_attempts ORDER BY id')]
    return source, frames, receipts


def verify_fixture(project, project_name, name, timestamps, repaired, replace):
    directory = project / 'videos' / name
    source, frames, attempts = fixture_snapshot(directory)
    initial_hash = digest(source)
    assert [row['pts'] for row in frames] == timestamps
    assert {row['frame_index'] for row in frames if row['repair_status'] == 'completed'} == repaired
    assert len(attempts) == len(repaired)
    outputs = {}
    for profile in ('preview', 'master', 'comparison'):
        command = ['video-assemble', project_name, name, '--output-profile', profile]
        if replace:
            command.append('--replace')
        rc = cli(*command)
        verified = cli('video-assembly-verify', project_name, name, '--output-name', profile)
        base = Fraction(verified['time_base'])
        assert [value * base * 1000 for value in verified['pts_ticks']] == timestamps
        assert verified['frame_count'] == verified['decoded_frames_verified'] == len(timestamps)
        assert Fraction(verified['final_frame_seconds']) == Fraction(40, 1000)
        assert verified['lossless_frames_verified'] == (len(timestamps) if profile == 'master' else None)
        expected_intervals = [b-a for a, b in zip(timestamps, timestamps[1:])] + [40]
        assert [value * base * 1000 for value in verified['playback_duration_ticks']] == expected_intervals
        if name == 'phase3b-vfr' and profile == 'master':
            assert [track['action'] for track in verified['tracks']] == ['copied', 'copied']
            assert all(track['packet_payload_match'] for track in verified['tracks'])
            assert all(track['sync_error_seconds'] == 0 for track in verified['tracks'])
        assert not rc['summary']['substitutions']
        outputs[profile] = {'path': rc['output'], 'receipt': rc['receipt'], 'bytes': rc['output_bytes'],
                            'encoding_seconds': rc['encode_seconds'], 'elapsed_seconds': rc['elapsed_seconds'],
                            'verification': verified}
    assert fixture_snapshot(directory) == (source, frames, attempts)
    assert digest(source) == initial_hash
    result = {'source_sha256': initial_hash, 'original_pts_ms': timestamps, 'existing_repairs': sorted(repaired),
              'additional_inference_attempts': 0, 'outputs': outputs}
    receipt = directory / 'assemblies' / 'acceptance.json'
    atomic_bytes(receipt, json.dumps(result, indent=2).encode())
    print(receipt)
    return source


def verify_partial(project, project_name, source, replace):
    name = 'phase3c-partial-check'
    cli('video-init', project_name, name, '--source', source)
    cli('video-analyze', project_name, name, '--frames', '0', '3', '--masks', source.parent / 'masks')
    cli('video-extract', project_name, name, '--all')
    error = cli('video-assembly-plan', project_name, name, expect=1)
    assert 'Resolve it or use --partial-preview' in error
    command = ['video-assemble', project_name, name, '--partial-preview']
    if replace:
        command.append('--replace')
    rc = cli(*command)
    assert rc['verification']['frame_count'] == 6
    assert [row['frame_index'] for row in rc['summary']['substitutions']] == [1, 3, 4, 5]
    receipt = project / 'videos' / name / 'assemblies' / 'acceptance.json'
    atomic_bytes(receipt, json.dumps({'strict_refusal': error.strip(), **rc}, indent=2).encode())
    print(receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='pvrs')
    parser.add_argument('--replace', action='store_true', help='Publish fresh versions and retain previous versions')
    args = parser.parse_args()
    configuration_directory()
    project = resolve_project(projects_directory(), args.project)
    for name, (pts, repaired) in FIXTURES.items():
        source = verify_fixture(project, args.project, name, pts, repaired, args.replace)
        if name == 'phase3b-vfr':
            verify_partial(project, args.project, source, args.replace)


if __name__ == '__main__':
    main()
