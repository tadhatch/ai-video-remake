"""Create a local lossless VFR fixture and exercise video extraction and mask planning."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw

from app.config import configuration_directory, projects_directory
from app.jobs import resolve_project
from app.video_media import digest

DAMAGE = {1, 4}
VFR_TIMESTAMPS = [0, 40, 120, 160, 280, 320]


def clean_frame(index, size):
    width, height = size
    image = Image.new('RGB', size)
    image.putdata([(120 + (x * 9 + y * 3) % 89, 75 + (x * 7 + index * 11) % 85,
                    46 + (y * 2 + index * 8) % 78) for y in range(height) for x in range(width)])
    return image


def fixture(directory, *, vfr=True, size=(160, 96), audio=True):
    directory.mkdir(parents=True, exist_ok=True)
    masks = directory / 'masks'
    masks.mkdir(exist_ok=True)
    target = directory / 'fixture.mkv'
    if target.exists():
        return target, masks
    durations = ('0.04', '0.08', '0.04', '0.12', '0.04', '0.04') if vfr else ('0.04',) * 6
    playlist = ['ffconcat version 1.0']
    for index, duration in enumerate(durations):
        image = clean_frame(index, size)
        mask = Image.new('L', size)
        if index in DAMAGE:
            ImageDraw.Draw(mask).polygon([(6, 15), (13, 11), (18, 19), (10, 21), (7, 28)], fill=255)
            image.paste((25, 20, 15), mask=mask)
        name = f'frame-{index:09d}.png'
        image.save(directory / name)
        mask.save(masks / name)
        playlist.extend([f"file '{name}'", f'duration {duration}'])
    (directory / 'frames.ffconcat').write_text('\n'.join(playlist) + '\n')
    (directory / 'fixture.srt').write_text('1\n00:00:00,000 --> 00:00:00,200\nSynthetic fixture\n')
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-n', '-f', 'concat', '-safe', '0',
               '-i', 'frames.ffconcat']
    if audio:
        command += ['-f', 'lavfi', '-i', 'sine=frequency=440:duration=0.4',
                    '-i', 'fixture.srt', '-map', '0:v', '-map', '1:a', '-map', '2:s',
                    '-c:a', 'pcm_s16le', '-c:s', 'srt']
    command += ['-c:v', 'ffv1', '-pix_fmt', 'bgr0', '-threads:v', '1', '-fps_mode', 'passthrough', target.name]
    subprocess.run(command, cwd=directory, check=True)
    return target, masks


def run(*args):
    result = subprocess.run([sys.executable, '-m', 'app.cli', *map(str, args)],
                            capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return result.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='pvrs')
    parser.add_argument('--name', default='phase3a-acceptance')
    args = parser.parse_args()
    configuration_directory()
    project = resolve_project(projects_directory(), args.project)
    if not (project / 'project.yaml').is_file():
        parser.error(f'Project does not exist: {project}')
    root = project / 'fixtures' / 'phase3a'
    if root.resolve() != project.resolve() / 'fixtures' / 'phase3a':
        raise ValueError('Fixture directory must stay inside the project')
    source, masks = fixture(root)
    original = digest(source)
    name = args.name
    destination = Path(run('video-init', args.project, name, '--source', source))
    extracted = json.loads(run('video-extract', args.project, name, '--frames', 0, 2))
    resumed = json.loads(run('video-resume', args.project, name))
    analyzed = json.loads(run('video-analyze', args.project, name, '--masks', masks))
    analysis_resume = json.loads(run('video-resume', args.project, name))
    flags = ['--strategy', 'regional', '--regional-min-edge', '384']
    benchmark = project / 'benchmarks' / 'quality-mps' / 'benchmark.yaml'
    if benchmark.is_file():
        flags += ['--benchmark', benchmark]
    plan = json.loads(run('video-plan', args.project, name, *flags))
    timeframe = json.loads(run('video-status', args.project, name, '--all'))
    assert plan['requires_repair'] == 2 and plan['eligible_for_skipping'] == 4
    assert plan['estimated_inference_requests'] == 2
    assert resumed['extraction']['written'] == 0 and analysis_resume['analysis']['written'] == 0
    from app.video_manifest import Manifest
    with Manifest.open(destination.parent) as manifest:
        assert [row['pts'] for row in manifest.rows()] == VFR_TIMESTAMPS
        assert len(manifest.metadata['audio']) == len(manifest.metadata['subtitles']) == 1
        for row in manifest.rows():
            with Image.open(manifest.artifact(row['frame_path'])) as decoded, Image.open(
                    root / f'{row["frame_id"]}.png') as expected:
                assert decoded.size == expected.size and decoded.tobytes() == expected.tobytes()
    assert digest(source) == original
    evidence = {'source_sha256': original, 'exact_decoded_pixels': True, 'pts': VFR_TIMESTAMPS,
                'initial_extraction': extracted, 'extraction_resume': resumed, 'analysis': analyzed,
                'analysis_resume': analysis_resume, 'plan': plan, 'frame_count': timeframe['total_frames']}
    (destination.parent / 'acceptance.json').write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()
