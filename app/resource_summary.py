"""Summarize recorded telemetry without contacting an inference backend."""
import argparse
import json
import math
from pathlib import Path

from .video_manifest import atomic_bytes


def summarize(samples, thresholds=None):
    def values(key):
        result = []
        for sample in samples:
            value = sample
            for part in key.split('.'):
                value = value.get(part) if isinstance(value, dict) else None
            if type(value) in (int, float) and math.isfinite(value):
                result.append(value)
        return result

    def reduce(key, operation):
        eligible = values(key)
        return operation(eligible) if eligible else None

    def growth(key):
        eligible = values(key)
        return max(0, max(eligible)-eligible[0]) if eligible else None

    return {'schema': 1, 'sample_count': len(samples),
            'thresholds': thresholds,
            'sampled_peaks': {key: reduce(key, max) for key in (
                'gpu_used_bytes', 'allocated_bytes', 'reserved_bytes', 'container_memory_bytes',
                'rss_bytes', 'temperature_c', 'gpu_utilization_percent')},
            'allocator_reported_peaks': {key: reduce(key, max) for key in (
                'peak_allocated_bytes', 'peak_reserved_bytes')},
            'minimum_available': {key: reduce(key, min) for key in (
                'wsl_available_bytes', 'host.available_bytes', 'disk_free_bytes', 'host.disk_free_bytes')},
            'paging_growth_from_first_available_sample': {key: growth(key) for key in (
                'wsl_swap_bytes', 'host.pagefile_used_bytes', 'swap_used_bytes')}}


def publish_summary(path):
    receipt = json.loads(path.read_text())
    result = path.with_name('resource-summary.json')
    atomic_bytes(result, (json.dumps(summarize(receipt['samples'], receipt.get('thresholds')), indent=2, allow_nan=False)+'\n').encode())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('resources', type=Path)
    print(publish_summary(parser.parse_args().resources))


if __name__ == '__main__':
    main()
