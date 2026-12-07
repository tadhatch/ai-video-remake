"""Prepare a new, non-sensitive sailboat source and binary masks for Phase 7B."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from app.scaling_fixture import frame


def prepare(destination, count=58, fps=12):
    if not 5 <= count <= 81 or fps < 1:
        raise ValueError('Select 5–81 frames and a positive integer FPS')
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix='.sailboat-') as temporary:
        stage = Path(temporary) / 'fixture'
        for group in ('damaged', 'masks', 'truth'):
            (stage / group).mkdir(parents=True)
        damage = {25, 27, 30, 32} if count >= 33 else {1, count // 2 + 1, count - 1}
        for index in range(count):
            original, _, _, _ = frame(index)
            mask = Image.new('L', original.size)
            if index in damage:
                x = 57 + index * 5 // 2
                ImageDraw.Draw(mask).rectangle((x - 9, 91, x + 13, 119), fill=255)
            damaged = Image.composite(Image.new('RGB', original.size, (29, 29, 29)), original, mask)
            for group, image in (('damaged', damaged), ('masks', mask), ('truth', original)):
                image.save(stage / group / f'frame-{index:09d}.png')
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-framerate', str(fps), '-i',
                        str(stage / 'damaged' / 'frame-%09d.png'), '-an', '-c:v', 'libx264rgb', '-crf', '0',
                        '-video_track_timescale', str(fps * 1000), str(stage / 'source.mp4')], check=True)
        stage.rename(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--count', type=int, default=58)
    parser.add_argument('--fps', type=int, default=12)
    args = parser.parse_args()
    prepare(args.destination, args.count, args.fps)
