"""Atomic project-root cache for validated provider masks and their provenance."""
import hashlib
import json
import re
from dataclasses import asdict, replace
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, PngImagePlugin

from .masks import MaskResult, acquire_mask, validate_mask


SCHEMA = 1


def normalized_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


class MaskCache:
    def __init__(self, projects):
        self.path = projects.resolve() / '.mask-cache'
        if self.path.is_symlink():
            raise ValueError('Mask cache directory must not be a symlink')

    def key(self, provider, source, mask_path):
        dependency_loader = getattr(provider, 'cache_dependencies', None)
        if dependency_loader is None:
            return None
        try:
            dependencies = dependency_loader(source, mask_path)
            if dependencies is None:
                return None
            identity = {'schema': SCHEMA, 'source': source.identifier,
                        'dimensions': source.dimensions, 'provider': provider.name,
                        'version': provider.version, 'configuration': getattr(provider, 'configuration', {}),
                        'dependencies': dependencies}
            return hashlib.sha256(normalized_json(identity).encode()).hexdigest()
        except (OSError, TypeError, ValueError):
            # Acquisition will report a missing or malformed provider input itself.
            return None

    def read(self, key, provider, source, mask_path):
        file = self.path / f'{key}.png'
        try:
            if file.is_symlink():
                return None
            data = file.read_bytes()
            with Image.open(BytesIO(data)) as image:
                entry = json.loads(image.info['mask_cache'])
                image.verify()
            mask = validate_mask(BytesIO(data), source.dimensions)
            result = MaskResult(**entry['result'])
            coverage = 100 * mask.histogram()[255] / (mask.width * mask.height)
            if (entry['schema'] != SCHEMA or entry['key'] != key
                    or entry['mask_sha256'] != hashlib.sha256(mask.tobytes()).hexdigest()
                    or result.source_identifier != source.identifier
                    or tuple(result.source_dimensions) != source.dimensions
                    or result.provider != provider.name or result.version != provider.version
                    or result.coverage_percentage != coverage
                    or result.status != ('valid' if coverage else 'empty')):
                return None
            location = result.mask_location
            if mask_path is not None and provider.name == 'manual':
                location = str(Path(mask_path).expanduser().resolve())
            return replace(result, mask_location=location, source_dimensions=source.dimensions), mask
        except (OSError, KeyError, TypeError, ValueError, SyntaxError, Image.DecompressionBombError):
            return None

    def write(self, key, result, mask):
        self.path.mkdir(parents=True, exist_ok=True)
        info = PngImagePlugin.PngInfo()
        entry = {'key': key, 'schema': SCHEMA, 'result': asdict(result),
                 'mask_sha256': hashlib.sha256(mask.tobytes()).hexdigest()}
        info.add_itxt('mask_cache', normalized_json(entry))
        temporary = None
        try:
            with NamedTemporaryFile(dir=self.path, prefix='.tmp-', delete=False) as stream:
                temporary = Path(stream.name)
                mask.save(stream, format='PNG', pnginfo=info)
            temporary.replace(self.path / f'{key}.png')
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def acquire(self, provider, source, mask_path, mode='use'):
        if mode not in ('use', 'bypass', 'refresh'):
            raise ValueError(f'Unknown cache mode: {mode}')
        key = self.key(provider, source, mask_path) if mode != 'bypass' else None
        cache_status = 'bypass' if mode == 'bypass' else 'unavailable'
        if key is not None:
            cache_status = 'refresh' if mode == 'refresh' else 'miss'
            if mode == 'use':
                cached = self.read(key, provider, source, mask_path)
                if cached is not None:
                    return cached[0], cached[1], {'status': 'hit', 'key': key}
        result, mask = acquire_mask(provider, source, mask_path)
        if key is not None and result.status in ('valid', 'empty'):
            if key == self.key(provider, source, mask_path):
                self.write(key, result, mask)
            else:
                cache_status = 'dependencies_changed'
        return result, mask, {'status': cache_status, 'key': key}

    def manage(self, *, clear=False):
        count, size = 0, 0
        for file in self.path.glob('*.png'):
            if not re.fullmatch(r'[0-9a-f]{64}\.png', file.name):
                continue
            try:
                if clear:
                    file.unlink()
                else:
                    size += file.lstat().st_size
                count += 1
            except FileNotFoundError:
                continue
        return {'directory': str(self.path), **({'removed': count} if clear else
                                                  {'entries': count, 'bytes': size})}
