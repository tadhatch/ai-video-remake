"""Prepare and verify local moving and VFR repair fixtures, including prompt recovery."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep
from urllib.parse import urlsplit

from PIL import Image, ImageDraw

from app.comfy import ComfyClient
from app.config import configuration_directory, projects_directory
from app.jobs import resolve_project
from app.video_manifest import Manifest
from app.video_media import digest
from app.video_repair import inspect

SEQUENCE = ('0.08', '0.08', '0.12', '0.08', '0.16', '0.08', '0.08', '0.12')
DAMAGE = {2, 5}
SETTINGS = ('--strategy', 'regional', '--regional-min-edge', '384', '--context-padding', '64',
            '--feather-radius', '0', '--width', '512', '--height', '512', '--strength', '0.85',
            '--steps', '12', '--cfg', '5.5', '--seed', '42')


def create_motion(directory):
    masks = directory / 'masks'
    reference = directory / 'reference'
    masks.mkdir(parents=True, exist_ok=True)
    reference.mkdir(exist_ok=True)
    source = directory / 'fixture.mkv'
    if source.is_file():
        return source, masks
    playlist = ['ffconcat version 1.0']
    for index, duration in enumerate(SEQUENCE):
        image = Image.new('RGB', (288, 168))
        draw = ImageDraw.Draw(image)
        for y in range(168):
            color = ((57+y, 110+y, 164+y//2) if y < 105 else
                     (24+(y%11), 97+(y%7), 117+((y+index)%13)))
            draw.line((0, y, 287, y), fill=color)
        draw.polygon([(0, 100), (33, 78), (67, 87), (111, 63), (150, 89), (190, 70),
                      (235, 93), (272, 64), (287, 76), (287, 106), (0, 106)], fill='#647f84')
        draw.polygon([(0, 104), (45, 95), (76, 102), (119, 94), (149, 103), (205, 91),
                      (260, 105), (287, 94), (287, 109), (0, 109)], fill='#4b6a63')
        for wave in range(50):
            x, y = (wave*53+index*4)%288, 109+(wave*17)%58
            draw.line((x, y, x+10+wave%19, y), fill=(49+wave%17, 127+wave%18, 143+wave%17))
        x = 36 + index * 25
        draw.polygon([(x-18, 116), (x+49, 116), (x+38, 128), (x-7, 128)], fill='#582b35')
        draw.line((x-13, 119, x+45, 119), fill='#a6594e', width=2)
        draw.polygon([(x+8, 63), (x+8, 113), (x-17, 111)], fill='#eed9a3')
        draw.polygon([(x+12, 58), (x+45, 113), (x+12, 113)], fill='#f2ede1')
        draw.line((x+10, 62, x+10, 116), fill='#694d3a', width=2)
        name = f'frame-{index:09d}.png'
        image.save(reference / name)
        mask = Image.new('L', image.size)
        if index in DAMAGE:
            ImageDraw.Draw(mask).polygon([(x+7, 93), (x+14, 88), (x+25, 94), (x+24, 104),
                                           (x+31, 110), (x+19, 119), (x+8, 112), (x+3, 104)], fill=255)
            image.paste((31, 26, 35), mask=mask)
        image.save(directory / name)
        mask.save(masks / name)
        playlist += [f"file '{name}'", f'duration {duration}']
    (directory / 'frames.ffconcat').write_text('\n'.join(playlist) + '\n')
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-n', '-f', 'concat', '-safe', '0',
                    '-i', 'frames.ffconcat', '-c:v', 'ffv1', '-pix_fmt', 'bgr0', '-threads:v', '1',
                    '-fps_mode', 'passthrough', source.name], cwd=directory, check=True)
    return source, masks


def cli(*args):
    return [sys.executable, '-m', 'app.cli', *map(str, args)]


def run(*args):
    return subprocess.run(cli(*args), capture_output=True, text=True, check=True).stdout


def prepare(project_name, project):
    local = project / 'fixtures'
    if local.resolve() != project.resolve() / 'fixtures':
        raise ValueError('Fixture directory must stay inside the project')
    moving = local / 'phase3b-motion'
    if moving.resolve() != local.resolve() / 'phase3b-motion':
        raise ValueError('Moving fixture directory must stay inside the project')
    motion, masks = create_motion(moving)
    for name, source, mask_dir in (
            ('phase3b-vfr', local / 'phase3a/fixture.mkv', local / 'phase3a/masks'),
            ('phase3b-motion', motion, masks)):
        run('video-init', project_name, name, '--source', source)
        run('video-analyze', project_name, name, '--masks', mask_dir)
    return motion


def interrupt_motion(project_name, project):
    name = 'phase3b-motion'
    directory = project / 'videos' / name
    backend = os.environ.get('COMFY_URL', 'http://127.0.0.1:8188')
    if urlsplit(backend).hostname not in ('localhost', '127.0.0.1', '::1'):
        raise ValueError('The interruption test requires a local backend')
    cmd = cli('--profile', 'mac-dev', 'video-repair', project_name, name, '--limit', 1, *SETTINGS,
              '--prompt', 'Repair the damaged patch, restoring the moving sailboat edge, sail fabric and reflective water.')
    with subprocess.Popen(cmd) as process:
        deadline = monotonic() + 60
        prompt_id = None
        while monotonic() < deadline and process.poll() is None:
            with Manifest.open(directory) as manifest:
                attempt = manifest.db.execute("SELECT job_path FROM repair_attempts WHERE state='running'").fetchone()
            if attempt and attempt['job_path']:
                import yaml
                record = yaml.safe_load((project / attempt['job_path'] / 'job.yaml').read_text())
                request = next((item for item in record.get('requests', []) if item.get('prompt_id')), None)
                if request and request['status'] == 'processing':
                    prompt_id = request['prompt_id']
                    process.send_signal(signal.SIGINT)
                    break
            sleep(0.15)
        if not prompt_id:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
            raise RuntimeError('The repair did not reach a submitted prompt in time')
        if process.wait(timeout=15) != 130:
            raise RuntimeError('The interrupted client did not exit with code 130')
    with Manifest.open(directory) as manifest:
        assert next(manifest.rows({'kind': 'frame', 'start': 2}))['repair_status'] == 'uncertain'
    with ComfyClient(backend) as client:
        client.wait(prompt_id, timeout=180)
    resumed = json.loads(run('video-repair-resume', project_name, name))
    assert resumed['recovered_repairs'] == 1 and resumed['actual_inference_requests'] == 1
    receipt = {'original_prompt_id': prompt_id, 'interrupted_state': 'uncertain', 'resume': resumed}
    (directory / 'interruption.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2))


def verify(project):
    for name, pts, repaired_indices in (
            ('phase3b-vfr', [0, 40, 120, 160, 280, 320], {1, 4}),
            ('phase3b-motion', [0, 80, 160, 280, 360, 520, 600, 680], DAMAGE)):
        directory = project / 'videos' / name
        with Manifest.open(directory) as manifest:
            source, _ = manifest.verify_source()
            rows = list(manifest.rows())
            assert [row['pts'] for row in rows] == pts
            expected = ['completed' if index in repaired_indices else 'skipped' for index in range(len(pts))]
            assert [inspect(manifest, row)[0] for row in rows] == expected
            receipts = [dict(row) for row in manifest.db.execute('SELECT * FROM repair_attempts ORDER BY id')]
            assert {row['frame_index'] for row in receipts} == repaired_indices
            assert len(receipts) == len(repaired_indices) and all(row['state'] == 'completed' for row in receipts)
            assert all(row['requests'] == 1 for row in receipts)
            skipped = [row for row in rows if row['repair_status'] == 'skipped']
            assert all(not json.loads(row['inference_jobs']) and digest(project / row['output_path'])
                       == row['frame_sha256'] for row in skipped)
            result = {'frame_count': len(pts), 'presentation_timestamps': pts, 'time_base': str(manifest.time_base),
                      'source_sha256': digest(source), 'verified_repaired': len(repaired_indices),
                      'verified_skipped': len(skipped), 'skipped_requests': 0,
                      'requests': sum(row['requests'] for row in receipts), 'attempts': receipts}
        (directory / 'acceptance.json').write_text(json.dumps(result, indent=2))
        print(f'{name}: {len(repaired_indices)} repairs, {len(skipped)} skips, all output hashes and PTS verified')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='pvrs')
    parser.add_argument('action', choices=('prepare', 'interrupt-motion', 'verify'))
    args = parser.parse_args()
    configuration_directory()
    project = resolve_project(projects_directory(), args.project)
    if not (project / 'project.yaml').is_file():
        parser.error('Project does not exist')
    if args.action == 'prepare':
        print(prepare(args.project, project))
    elif args.action == 'interrupt-motion':
        interrupt_motion(args.project, project)
    else:
        verify(project)


if __name__ == '__main__':
    main()
