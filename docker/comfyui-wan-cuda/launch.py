"""Start stock ComfyUI and serve read-only telemetry on the local workstation."""
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import psutil
import torch

COMFY = '/opt/ComfyUI'
STATE = Path('/state')


def integer(path):
    return int(Path(path).read_text().strip())


def parse_gpu_sample(output):
    rows = output.strip().splitlines()
    fields = [value.strip() for value in rows[0].split(',')] if len(rows) == 1 else []
    if len(fields) != 4 or any(not re.fullmatch(r'[0-9]+(?:\.[0-9]+)?', value) for value in fields):
        raise ValueError('Expected one NVIDIA telemetry row with four unsigned decimal fields')
    used, total, utilization, temperature = map(Decimal, fields)
    if not (0 <= used <= total < 2**43 and total > 0
            and 0 <= utilization <= 100 and 0 <= temperature <= 150):
        raise ValueError('NVIDIA telemetry measurement out of range')

    def mib_bytes(value):
        numerator, denominator = value.as_integer_ratio()
        return (numerator * 2**20) // denominator

    if mib_bytes(total) == 0:
        raise ValueError('NVIDIA total memory is below one byte')
    return {
        'gpu_used_bytes': mib_bytes(used), 'gpu_total_bytes': mib_bytes(total),
        'gpu_utilization_percent': float(utilization), 'temperature_c': float(temperature),
    }


def sample():
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu',
                                  '--format=csv,noheader,nounits'], text=True, timeout=3)
    measurements = parse_gpu_sample(gpu)
    host = json.loads((STATE/'windows-memory.json').read_text(encoding='utf-8-sig'))
    return {
        'epoch': time.time(), **measurements,
        'allocated_bytes': torch.cuda.memory_allocated(), 'reserved_bytes': torch.cuda.memory_reserved(),
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
        'container_memory_bytes': integer('/sys/fs/cgroup/memory.current'),
        'container_limit_bytes': integer('/sys/fs/cgroup/memory.max'),
        'wsl_available_bytes': psutil.virtual_memory().available, 'wsl_swap_bytes': psutil.swap_memory().used,
        'host': host, 'disk_free_bytes': min(shutil.disk_usage(path).free for path in
                                            (STATE, Path(COMFY)/'output', Path(COMFY)/'input')),
    }


class Telemetry(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != '/resources':
            self.send_error(404)
            return
        try:
            payload = json.dumps(sample()).encode()
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.send_error(503, str(error))
            return
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(payload)


if __name__ == '__main__':
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 5)
    threading.Thread(target=ThreadingHTTPServer(('0.0.0.0', 8189), Telemetry).serve_forever, daemon=True).start()
    (STATE/'user').mkdir(exist_ok=True)
    (STATE/'temp').mkdir(exist_ok=True)
    os.chdir(COMFY)
    sys.path.insert(0, COMFY)
    sys.argv = ['main.py', '--listen', '0.0.0.0', '--port', '8188', '--lowvram', '--force-fp16',
                '--disable-xformers', '--use-split-cross-attention', '--disable-all-custom-nodes',
                '--disable-api-nodes', '--disable-auto-launch', '--user-directory', '/state/user',
                '--temp-directory', '/state/temp']
    runpy.run_path('main.py', run_name='__main__')
