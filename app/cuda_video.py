"""Validation for private CUDA backend telemetry and stop limits."""
import math
import time
from urllib.parse import urlsplit

import httpx


DEFAULT_MAX_TEMPERATURE_C = 83


def thermal_threshold(value=None):
    if value is None:
        return DEFAULT_MAX_TEMPERATURE_C
    if isinstance(value, bool):
        raise ValueError('GPU temperature threshold must be between 83 and 85°C')
    try:
        threshold = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('GPU temperature threshold must be between 83 and 85°C') from error
    if not DEFAULT_MAX_TEMPERATURE_C <= threshold <= 85:
        raise ValueError('GPU temperature threshold must be between 83 and 85°C')
    return threshold


def loopback(url):
    parsed = urlsplit(url)
    if (parsed.scheme != 'http' or parsed.hostname not in {'127.0.0.1', 'localhost', '::1'}
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path not in ('', '/')):
        raise ValueError('Expected a loopback HTTP endpoint')
    return url.rstrip('/')


def collect(url):
    response = httpx.get(loopback(url)+'/resources', timeout=5, trust_env=False)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError('Invalid CUDA telemetry response')
    return data


def limit_reason(sample, initial, limits, now=None):
    now = time.time() if now is None else now
    required = ('epoch', 'gpu_used_bytes', 'gpu_total_bytes', 'gpu_utilization_percent',
                'temperature_c', 'allocated_bytes', 'reserved_bytes', 'peak_allocated_bytes',
                'peak_reserved_bytes', 'container_memory_bytes', 'container_limit_bytes',
                'wsl_available_bytes', 'wsl_swap_bytes', 'disk_free_bytes')
    host = sample.get('host', {})
    host_keys = ('epoch', 'available_bytes', 'pagefile_used_bytes', 'disk_free_bytes')
    def valid(value):
        return type(value) is int and value >= 0 or type(value) is float and math.isfinite(value) and value >= 0

    if (any(not valid(sample.get(key)) for key in required)
            or not isinstance(host, dict) or any(not valid(host.get(key)) for key in host_keys)):
        return 'required CUDA telemetry is missing'
    if abs(now-sample['epoch']) > 15 or abs(now-host['epoch']) > 15:
        return 'CUDA or Windows telemetry is stale'
    if min(sample['disk_free_bytes'], host['disk_free_bytes']) < limits['min_free_bytes']:
        return 'WSL or Windows disk headroom exhausted'
    if sample['temperature_c'] >= limits['max_temperature_c']:
        return 'GPU temperature threshold exceeded'
    if sample['container_memory_bytes'] >= .95*sample['container_limit_bytes']:
        return 'container memory threshold exceeded'
    if min(host['available_bytes'], sample['wsl_available_bytes']) < limits['min_available_bytes']:
        return 'host or WSL memory headroom exhausted'
    if (sample['wsl_swap_bytes']-initial['wsl_swap_bytes'] >= limits['max_paging_growth_bytes']
            or host['pagefile_used_bytes']-initial['host']['pagefile_used_bytes'] >= limits['max_paging_growth_bytes']):
        return 'WSL or Windows paging threshold exceeded'
    return None
