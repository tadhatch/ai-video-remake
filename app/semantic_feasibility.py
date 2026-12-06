"""Offline synthetic semantic benchmark inputs. This module never invokes a model."""
import argparse
from fractions import Fraction
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from app.config import ROOT, configuration_directory, projects_directory
from app.scaling_fixture import frame


CROP = (118, 72, 198, 145)
CASES = {
    'a-scene': ([(38, 'clean')], 'Lake, shore, sky and sailboat with triangular sails and a brown hull.'),
    'b-damaged': ([(40, 'overlay')], 'The marked rectangle is damage. Continue locally visible sail, hull and lake.'),
    'c-reference': ([(40, 'overlay'), (30, 'clean'), (48, 'clean')],
                    'Use frames 30 and 48 to infer the same boat at a different horizontal position.'),
    'd-sparse': ([(18, 'clean'), (40, 'damaged'), (57, 'clean')],
                 'Boat moves right across a stable background. Distinguish water texture and illumination from camera motion.'),
    'd-dense': ([(18, 'clean'), (30, 'clean'), (40, 'damaged'), (48, 'clean'), (57, 'clean')],
                'Boat moves right. The center damage obscures the boat temporarily. The background geometry is stable.'),
    'e-uncertain': ([(40, 'unknown'), (41, 'unknown'), (42, 'unknown')],
                   'The opaque near-water patch lacks visible evidence for fine texture or any exact hidden object.'),
    'f-boundary': ([(40, 'damaged'), (40, 'mask'), (40, 'crop')],
                   'Continue sail and hull within the foreground and lake texture in the background. Keep the boundary distinct.'),
    'g-cut': ([(33, 'cut-lake'), (34, 'cut-lake'), (35, 'cut-brick'), (36, 'cut-brick')],
              'A hard cut at frame 35 replaces the lake and boat with brick and an arrow sign. Do not transfer the boat.'),
}


def prepare(destination):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    controls = runpy.run_path(str(ROOT/'scripts/temporal-acceptance.py'))
    size = (320, 192)
    scenes = controls['scenery'](size)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        staging = Path(scratch)/'benchmark'
        staging.mkdir()
        expectations = {}
        for case, (sequence, expected) in CASES.items():
            directory = staging/case
            directory.mkdir()
            inputs = []
            for position, (index, role) in enumerate(sequence):
                clean, _, mask, damaged = frame(index)
                origin = clean if role == 'clean' else damaged
                crop = CROP if role == 'crop' else None
                if role.startswith('cut-'):
                    origin, *_ = controls['truth_frame'](scenes, size, index, 48, 35)
                    image = origin
                elif role == 'clean':
                    image = clean
                elif role == 'mask':
                    image = mask
                elif role == 'overlay':
                    image = Image.composite(Image.blend(damaged, Image.new('RGB', size, 'magenta'), .55), damaged, mask)
                elif role == 'unknown':
                    image = clean.copy()
                    ImageDraw.Draw(image).rectangle((237, 126, 297, 172), fill=(29, 29, 29))
                    origin = image
                else:
                    image = damaged.crop(crop) if crop else damaged
                path = directory/f'{position:02}-{role}.png'
                image.save(path)
                inputs.append({'file': path.name, 'index': index, 'pts': str(Fraction(index, 12)), 'role': role,
                               'crop': crop, 'source_pixels_sha256': sha256(origin.tobytes()).hexdigest(),
                               'input_sha256': sha256(path.read_bytes()).hexdigest(), 'dimensions': image.size})
            (directory/'inputs.json').write_text(json.dumps(inputs, indent=2)+'\n')
            expectations[case] = expected
        (staging/'review-only.json').write_text(json.dumps(expectations, indent=2)+'\n')
        sections = []
        for case, expected in expectations.items():
            folder = staging/case
            entries = json.loads((folder/'inputs.json').read_text())
            images = ''.join(
                f'<figure><figcaption>{entry["role"]}, frame {entry["index"]} at {entry["pts"]} s</figcaption>'
                f'<img src="{case}/{entry["file"]}" alt="{entry["role"]}"></figure>' for entry in entries
            )
            sections.append(f'<section><h2>{case}</h2><p>{escape(expected)}</p><div>{images}</div></section>')
        (staging/'review.html').write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8"><title>Semantic fixture review</title>'
            '<style>body{font:16px system-ui;margin:2rem}section div{display:flex;flex-wrap:wrap;gap:1rem}'
            'figure{margin:0}img{max-width:290px}</style><h1>Semantic fixture review</h1>'
            '<p>Offline preparation only. No model responses or resource measurements collected.</p>'
            + ''.join(sections) + '</html>')
        staging.rename(destination)


def main():
    configuration_directory()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare',))
    parser.add_argument('--output', type=Path,
                        default=projects_directory()/'pvrs/benchmarks/phase6g1/inputs')
    args = parser.parse_args()
    prepare(args.output)
    print(args.output)


if __name__ == '__main__':
    main()
