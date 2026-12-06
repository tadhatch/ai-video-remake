"""Phase 6F fixture specifications and matched comparison rules."""
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from app.native_video import write
from app.video_media import digest


ARMS = {'b': (21, None), 'c': (21, (87, 70, 137, 132)), 'd': (60, None)}
STAGES = ('a', *ARMS, *(f'confirm-{arm}' for arm in ARMS))


def prepare(fixture):
    target = fixture/'references'
    if target.exists():
        return
    with TemporaryDirectory(dir=fixture) as scratch:
        stage = Path(scratch)/'references'
        stage.mkdir()
        entries = {}
        for arm, (index, crop) in ARMS.items():
            source = fixture/'truth'/f'frame-{index:09d}.png'
            with Image.open(source) as frame:
                image = frame.crop(crop) if crop else frame.copy()
            output = stage/f'{arm}.png'
            image.save(output)
            entries[arm] = {'source_frame': index, 'source_frame_sha256': digest(source),
                            'crop': list(crop) if crop else None, 'sha256': digest(output)}
        write(stage/'references.json', entries)
        stage.rename(target)
