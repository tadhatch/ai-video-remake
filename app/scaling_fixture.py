"""Deterministic, source-resolution ground truth for centered Wan windows."""
from fractions import Fraction
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from app.native_video import write
from app.video_media import digest, frame_inventory, probe_video


COUNT = 81
SIZE = (320, 192)


def frame(index):
    reference = Image.new('RGB', SIZE)
    draw = ImageDraw.Draw(reference)
    illumination = abs(index-40)//3
    for y in range(SIZE[1]):
        color = ((106+y//3, 159+y//4, 198+y//5) if y < 75
                 else (47+y//5, 92+y//5, 119+y//4))
        draw.line((0, y, SIZE[0]-1, y), fill=tuple(value+illumination for value in color))
    draw.polygon([(0, 77), (40, 55), (92, 45), (133, 63), (171, 52),
                  (232, 68), (271, 51), (319, 66), (319, 77)], fill=(56, 94, 79))
    for y in range(84, 190, 5):
        for x in range((13*y+index)%23, 315, 39):
            draw.line((x, y, x+8+y//14, y), fill=(83+illumination, 132, 160))
    x = 57+index*5//2
    shapes = [
        ([(x-17, 118), (x+24, 118), (x+15, 128), (x-12, 128)], (127, 58, 34)),
        ([(x, 76), (x-15, 114), (x, 114)], (239-illumination, 230, 199)),
        ([(x+3, 84), (x+19, 115), (x+3, 115)], (211, 102+illumination, 53)),
    ]
    foreground = Image.new('L', SIZE)
    for polygon, color in shapes:
        draw.polygon(polygon, fill=color)
        ImageDraw.Draw(foreground).polygon(polygon, fill=255)
    mask = Image.new('L', SIZE)
    if index % 3 != 0:
        ImageDraw.Draw(mask).rectangle((142, 96, 174, 124), fill=255)
    damaged = Image.composite(Image.new('RGB', SIZE, (29, 29, 29)), reference, mask)
    return reference, foreground, mask, damaged


def prepare(destination):
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch)/'fixture'
        groups = ('truth', 'foreground', 'masks', 'damaged')
        for group in groups:
            (stage/group).mkdir(parents=True)
        for index in range(COUNT):
            for group, image in zip(groups, frame(index)):
                image.save(stage/group/f'frame-{index:09d}.png')
        video = stage/'source.mp4'
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-framerate', '12', '-i',
                        str(stage/'damaged'/'frame-%09d.png'), '-an', '-c:v', 'libx264rgb',
                        '-crf', '0', '-pix_fmt', 'rgb24', str(video)], check=True)
        info, _ = probe_video(video)
        stream = info['video']
        base = Fraction(stream['time_base'])
        rows = [{'index': i, 'pts': str(pts*base), 'mask': f'masks/frame-{i:09d}.png'}
                for i, pts, *_ in frame_inventory(video, stream)]
        if len(rows) != COUNT:
            raise ValueError('Temporal fixture did not encode the expected frame count')
        assets = [file for group in groups for file in sorted((stage/group).iterdir())]
        write(stage/'inventory.json', {'source_sha256': info['sha256'], 'frames': rows,
                                      'assets': {str(file.relative_to(stage)): digest(file) for file in assets}})
        stage.rename(destination)
