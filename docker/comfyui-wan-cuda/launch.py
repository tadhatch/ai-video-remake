"""Start stock ComfyUI and serve read-only telemetry on the local workstation."""
import json
import os
from pathlib import Path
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


def sample():
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu',
                                  '--format=csv,noheader,nounits'], text=True, timeout=3).splitlines()[0]
    used, total, utilization, temperature = (int(value.strip()) for value in gpu.split(','))
    host = json.loads((STATE/'windows-memory.json').read_text(encoding='utf-8-sig'))
    return {
        'epoch': time.time(), 'gpu_used_bytes': used*2**20, 'gpu_total_bytes': total*2**20,
        'gpu_utilization_percent': utilization, 'temperature_c': temperature,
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
