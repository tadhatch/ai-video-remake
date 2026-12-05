"""Generate a local moving repair-diagnostic control, without model inference."""
import argparse
import json
import math
import os
import random
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance

from app.config import configuration_directory, projects_directory
from app.jobs import resolve_project
from app.video_manifest import atomic_bytes
from app.video_media import digest


def scenery(size):
    width, height = size
    rng = random.Random(17)
    horizon = int(height * 0.54)
    span = width + 100
    lake = Image.new('RGB', (span, height))
    draw = ImageDraw.Draw(lake)
    for y in range(height):
        color = (61 + 96*y//height, 119 + 64*y//height, 167 + 48*y//height) if y < horizon else (
            24, 94 + y%12, 116 + y%16)
        draw.line((0, y, span, y), fill=color)
    vertices = [(x, horizon-rng.randrange(7, max(8, height//4))) for x in range(0, span+25, 24)]
    draw.polygon(vertices + [(span, horizon + 4), (0, horizon + 4)], fill='#638578')
    for _ in range(span * 2):
        x, y = rng.randrange(span), rng.randrange(horizon+6, height)
        draw.line((x, y, x+rng.randrange(2, 18), y), fill=(47+rng.randrange(40), 113+rng.randrange(26), 132+rng.randrange(29)))
    brick = Image.new('RGB', size, '#754737')
    draw = ImageDraw.Draw(brick)
    for index, y in enumerate(range(0, height, 15)):
        for x in range(-14 if index % 2 else 0, width, 28):
            draw.rectangle((x+1, y+1, x+26, y+13),
                           fill=(151+rng.randrange(34), 83+rng.randrange(23), 47+rng.randrange(25)))
    for _ in range(width * 5):
        x, y = rng.randrange(width), rng.randrange(height)
        draw.point((x,y), fill=(145+rng.randrange(34), 78+rng.randrange(26), 45+rng.randrange(28)))
    return lake, brick, horizon


def truth_frame(scenes, size, index, count, cut):
    width, height = size
    lake, brick, horizon = scenes
    if index >= cut:
        image = brick.copy()
        draw = ImageDraw.Draw(image)
        x, y = width//2, height//2
        draw.rounded_rectangle((x-33,y-18,x+33,y+18), radius=4, fill='#142d33', outline='#f6e2ac', width=2)
        draw.line((x-19,y,x+19,y), fill='#f6e2ac', width=2)
        draw.line((x+10,y-9,x+20,y,x+10,y+9), fill='#f6e2ac', width=2)
        return image, x, y
    movement = max(0, index - count//8)
    shift = round(0.6*movement)
    image = lake.crop((shift,0,shift+width,height))
    draw = ImageDraw.Draw(image)
    x, y = round(width*(0.22 + 0.47*index/max(1, cut-1))), horizon+21+round(2*math.sin(index/3))
    draw.polygon([(x-20,y+3),(x+28,y+3),(x+19,y+13),(x-13,y+13)], fill='#813e40')
    draw.polygon([(x,y-38),(x,y+1),(x-19,y+1)], fill='#ffe2a6')
    draw.polygon([(x+3,y-36),(x+25,y+1),(x+3,y+1)], fill='#f7eee2')
    draw.line((x+1,y-40,x+1,y+4), fill='#523931', width=2)
    return ImageEnhance.Brightness(image).enhance(0.91+0.19*index/max(1,cut-1)), x, y-13


def encode(directory, fps, output, preview=False):
    signature = ['ffmpeg','-nostdin','-v','error','-n','-framerate',str(fps),'-i',str(directory/'frame-%09d.png')]
    codec = (['-c:v','libx264','-bf','0','-pix_fmt','yuv420p'] if preview
             else ['-c:v','ffv1','-pix_fmt','bgr0'])
    subprocess.run([*signature,*codec,'-threads:v','1',str(output)], check=True)


def create_fixture(directory, fps, duration, size):
    width, height = size
    if min(width, height) < 112 or width%2 or height%2 or not 2 <= duration <= 5 or not 8 <= fps <= 60:
        raise ValueError('Use 2–5 seconds, 8–60 fps, and even dimensions of at least 112×112')
    receipt = directory / 'control.json'
    settings = {'fps': str(fps), 'duration_seconds': duration, 'dimensions': list(size)}
    if receipt.exists():
        if json.loads(receipt.read_text())['settings'] != settings:
            raise ValueError('Choose a new fixture name for changed settings')
        return receipt
    dirs = {name: directory/name for name in ('original', 'candidate', 'truth', 'masks')}
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    count = round(duration*float(fps))
    cut = round(.73*count)
    events = {round(.25*count): 'isolated chroma flash',
              round(.48*count): 'persistent damage, faithful simulated repair',
              round(.48*count)+1: 'persistent damage, geometry discontinuity',
              round(.48*count)+2: 'persistent damage, faithful simulated repair',
              round(.88*count): 'isolated luminance flash'}
    hashes = {}
    scenes = scenery(size)
    for index in range(count):
        image, x, y = truth_frame(scenes, size, index, count, cut)
        original, candidate = image.copy(), image.copy()
        mask = Image.new('L', size)
        effect = events.get(index)
        if effect:
            polygon = [(x-11,y-9),(x-3,y-14),(x+9,y-9),(x+13,y+4),(x+7,y+12),(x-9,y+10),(x-14,y+2)]
            ImageDraw.Draw(mask).polygon(polygon, fill=255)
            original.paste((29, 25, 26), mask=mask)
            if 'flash' in effect:
                color = (240, 46, 95) if 'chroma' in effect else (250, 247, 226)
                candidate.paste(Image.blend(image, Image.new('RGB', size, color), .62), mask=mask)
            elif 'geometry' in effect:
                shifted = Image.new('RGB', size)
                shifted.paste(image, (8, 0))
                candidate.paste(shifted, mask=mask)
        frame_id = f'frame-{index:09d}'
        for role, rendered in (('original', original), ('candidate', candidate), ('truth', image), ('masks', mask)):
            rendered.save(dirs[role] / f'{frame_id}.png')
        hashes[frame_id] = {'mask': digest(dirs['masks'] / f'{frame_id}.png'),
                            'ground_truth': digest(dirs['truth'] / f'{frame_id}.png')}
    for role, name, preview in (('original','original.mkv',False),('candidate','candidate.mkv',False),
                                ('truth','ground-truth.mkv',False),('candidate','preview.mp4',True),
                                ('truth','truth-preview.mp4',True)):
        output = directory / name
        if not output.is_file():
            encode(dirs[role], fps, output, preview)
    metadata = {'kind': 'simulated temporal defects', 'settings': settings,
                'original': 'original.mkv', 'original_sha256': digest(directory/'original.mkv'),
                'candidate': 'candidate.mkv', 'candidate_sha256': digest(directory/'candidate.mkv'),
                'truth_frames': 'truth', 'truth_video': 'ground-truth.mkv', 'masks': 'masks',
                'preview': 'preview.mp4', 'truth_preview': 'truth-preview.mp4',
                'simulated_repairs': sorted(events), 'injected_events': events,
                'scene_cuts': [cut], 'stationary_camera_frames': list(range(count//8)),
                'frame_hashes': hashes, 'inference_requests': 0}
    atomic_bytes(receipt, json.dumps(metadata, indent=2).encode())
    return receipt


def run(*args, results=False):
    command = [sys.executable,'-m','app.cli',*map(str,args)]
    process = subprocess.run(command,capture_output=True,text=True,
                             env={**os.environ,'COMFY_URL':'http://127.0.0.1:1'})
    if process.returncode:
        raise RuntimeError(process.stderr or process.stdout)
    return json.loads(process.stdout) if results else process.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='pvrs')
    parser.add_argument('--name', default='phase4a-controls')
    parser.add_argument('--width', type=int, default=320)
    parser.add_argument('--height', type=int, default=192)
    parser.add_argument('--fps', type=Fraction, default=Fraction(12))
    parser.add_argument('--seconds', type=float, default=4)
    args = parser.parse_args()
    configuration_directory()
    project = resolve_project(projects_directory(),args.project)
    if not (project/'project.yaml').is_file():
        parser.error('Project does not exist')
    fixture_root = project.resolve()/'fixtures'
    directory = resolve_project(fixture_root, args.name)
    if directory.resolve() != fixture_root / args.name or fixture_root.is_symlink():
        parser.error('Fixture path must remain inside the project')
    receipt = create_fixture(directory, args.fps, args.seconds, (args.width,args.height))
    run('video-init',args.project,args.name,'--source',directory/'original.mkv')
    run('video-extract',args.project,args.name,'--all')
    report = run('video-temporal-analyze',args.project,args.name,'--control',receipt,results=True)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
