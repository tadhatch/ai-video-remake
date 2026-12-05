"""Local mask providers, validation, and preview, independent of inference."""
import hashlib
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from time import monotonic
from typing import Optional, Protocol, Tuple

import yaml
from PIL import Image

from .config import configuration_directory


@dataclass(frozen=True)
class MaskSource:
    path: Path
    identifier: str
    dimensions: Tuple[int, int]
    frame_index: Optional[int] = None
    # Presentation time as integer ticks with a rational time base.
    pts: Optional[int] = None
    time_base: Optional[Tuple[int, int]] = None


@dataclass(frozen=True)
class MaskResult:
    provider: str
    version: str
    source_identifier: str
    mask_location: Optional[str]
    source_dimensions: Tuple[int, int]
    coverage_percentage: Optional[float]
    duration_seconds: float
    status: str
    confidence: Optional[float] = None
    diagnostic: Optional[str] = None


class MaskProvider(Protocol):
    name: str
    version: str

    def acquire(self, source: MaskSource, mask_path: Optional[str]) -> MaskResult:
        """Return a PNG candidate, a failure, or a candidate requiring review."""


class ManualMaskProvider:
    name = 'manual'
    version = '1'

    def cache_dependencies(self, source, mask_path):
        if not mask_path:
            return None
        data = Path(mask_path).expanduser().read_bytes()
        return {'manual_mask_sha256': hashlib.sha256(data).hexdigest()}

    def acquire(self, source, mask_path):
        return MaskResult(self.name, self.version, source.identifier, mask_path,
                          source.dimensions, None, 0, 'candidate')


class MaskProviderRegistry:
    def __init__(self):
        self.factories = {}

    def register(self, name, factory):
        if not name or name in self.factories:
            raise ValueError(f'Invalid or duplicate mask provider type: {name!r}')
        self.factories[name] = factory

    def create(self, name, options):
        if name not in self.factories:
            raise ValueError(f'Unknown mask provider type: {name}')
        return self.factories[name](**options)


registry = MaskProviderRegistry()
registry.register('manual', ManualMaskProvider)


@dataclass(frozen=True)
class ConfiguredProvider:
    provider: MaskProvider
    configuration: dict

    @property
    def name(self):
        return self.provider.name

    @property
    def version(self):
        return self.provider.version

    def acquire(self, source, mask_path):
        return self.provider.acquire(source, mask_path)

    def cache_dependencies(self, source, mask_path):
        dependencies = getattr(self.provider, 'cache_dependencies', None)
        return dependencies(source, mask_path) if dependencies else None


def load_provider(name=None, config_dir=None, providers=registry):
    file = configuration_directory(config_dir) / 'mask_providers.yaml'
    config = yaml.safe_load(file.read_text())
    if not isinstance(config, dict) or not isinstance(config.get('providers'), dict):
        raise ValueError('mask_providers.yaml must define a providers mapping')
    name = name or config.get('default')
    if not isinstance(name, str) or name not in config['providers']:
        raise ValueError(f'Unknown configured mask provider: {name}')
    entry = config['providers'][name]
    if (not isinstance(entry, dict) or not isinstance(entry.get('type'), str)
            or not isinstance(entry.get('options', {}), dict)
            or set(entry) - {'type', 'options'}):
        raise ValueError(f'Invalid configuration for mask provider: {name}')
    try:
        options = entry.get('options', {})
        provider = providers.create(entry['type'], options)
        return ConfiguredProvider(provider, {'type': entry['type'], 'options': options})
    except TypeError as error:
        raise ValueError(f'Invalid options for mask provider {name}: {error}') from error


def read_source(data):
    with Image.open(BytesIO(data)) as image:
        if image.format != 'PNG' or image.n_frames != 1 or image.mode not in ('RGB', 'RGBA') or data[24] != 8:
            raise ValueError('Source must be a single-frame 8-bit RGB or RGBA PNG')
        if image.mode == 'RGB' and 'transparency' in image.info:
            return image.convert('RGBA')
        return image.copy()


def validate_mask(path, dimensions):
    with Image.open(path) as image:
        if (image.format != 'PNG' or image.n_frames != 1
                or image.mode not in ('1', 'L', 'RGB') or 'transparency' in image.info):
            raise ValueError('Mask must be a single-frame opaque binary PNG')
        if image.size != dimensions:
            raise ValueError(f'Mask dimensions {image.size} must match source {dimensions}')
        gray = image.convert('L')
        channels = image.split() if image.mode == 'RGB' else (gray,)
        if any(channel.tobytes() != gray.tobytes() for channel in channels) or any(gray.histogram()[1:255]):
            raise ValueError('Mask must contain only black and white pixels')
        return gray


def acquire_mask(provider, source, mask_path=None):
    start = monotonic()
    result = MaskResult(provider.name, provider.version, source.identifier, None,
                        source.dimensions, None, 0, 'provider_failed')
    mask = None
    try:
        candidate = provider.acquire(source, mask_path)
        if not isinstance(candidate, MaskResult) or candidate.status not in (
            'candidate', 'review_required', 'provider_failed'
        ):
            raise ValueError('Provider returned an unsupported mask result')
        if (candidate.source_identifier != source.identifier
                or candidate.source_dimensions != source.dimensions):
            raise ValueError('Provider result does not match the requested source')
        if candidate.provider != provider.name or candidate.version != provider.version:
            raise ValueError('Provider result does not match its registered name and version')
        result = candidate
    except Exception as error:
        result = replace(result, status='provider_failed', diagnostic=str(error))
    if result.status in ('candidate', 'review_required'):
        try:
            if not result.mask_location:
                raise ValueError('Supply a PNG mask with --mask or configure a provider that produces one')
            path = Path(result.mask_location).expanduser().resolve()
            result = replace(result, mask_location=str(path))
            mask = validate_mask(path, source.dimensions)
            coverage = 100 * mask.histogram()[255] / (mask.width * mask.height)
            status = result.status if result.status == 'review_required' else ('valid' if coverage else 'empty')
            result = replace(result, coverage_percentage=coverage, status=status)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            result = replace(result, status='invalid', diagnostic=str(error))
    return replace(result, duration_seconds=monotonic() - start), mask


def mask_preview(source, mask):
    overlay = Image.blend(source.convert('RGB'), Image.new('RGB', source.size, '#ff3030'), 0.5)
    return Image.composite(overlay, source.convert('RGB'), mask)
