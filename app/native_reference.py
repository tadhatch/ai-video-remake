"""Deterministic local image preparation for Wan VACE reference conditioning."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

from .native_restore import canvas_box


MAX_BYTES = 32 * 2**20
MAX_PIXELS = 24_000_000
PREPROCESSING = 'exif-transpose, RGB without color profile conversion, Lanczos aspect-fit, centered neutral-gray pad'


def prepare(path, dimensions):
    path = Path(path).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in ('.png', '.jpg', '.jpeg'):
        raise ValueError('Reference must be a local PNG or JPEG file')
    with path.open('rb') as source:
        original = source.read(MAX_BYTES + 1)
    if len(original) > MAX_BYTES:
        raise ValueError('Reference exceeds 32 MiB')
    expected = 'PNG' if path.suffix.lower() == '.png' else 'JPEG'
    try:
        with Image.open(BytesIO(original)) as source:
            if (source.format != expected or getattr(source, 'n_frames', 1) != 1
                    or source.width * source.height > MAX_PIXELS):
                raise ValueError('Reference must be a single PNG or JPEG image of at most 24 megapixels')
            original_dimensions = list(source.size)
            orientation = source.getexif().get(274, 1)
            if orientation not in range(1, 9):
                raise ValueError('Reference EXIF orientation is invalid')
            oriented = ImageOps.exif_transpose(source)
            rgba = oriented.convert('RGBA')
            image = Image.new('RGB', rgba.size, (128, 128, 128))
            image.paste(rgba, mask=rgba.getchannel('A'))
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError('Unable to decode reference image') from error
    left, top, right, bottom = canvas_box(image.size, dimensions)
    fitted = image.resize((right-left, bottom-top), Image.Resampling.LANCZOS)
    canvas = Image.new('RGB', dimensions, (128, 128, 128))
    canvas.paste(fitted, (left, top))
    buffer = BytesIO()
    canvas.save(buffer, format='PNG')
    processed = buffer.getvalue()
    return processed, {'path': str(path), 'format': expected, 'original_sha256': sha256(original).hexdigest(),
                       'processed_sha256': sha256(processed).hexdigest(), 'original_dimensions': original_dimensions,
                       'oriented_dimensions': list(image.size), 'processed_dimensions': list(dimensions),
                       'content_box': [left, top, left+fitted.width, top+fitted.height], 'exif_orientation': orientation,
                       'preprocessing': PREPROCESSING, 'output_mapping': 'backend trims reference latent before VAE decode'}
