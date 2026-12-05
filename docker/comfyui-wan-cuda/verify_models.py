"""Verify the approved bytes on the GPU host using the manifest on standard input."""
import hashlib
import json
from pathlib import Path
import sys

import yaml

profile = yaml.safe_load(sys.stdin)
root = Path('/opt/ComfyUI/models')
verified = {}
for name, (expected_size, expected_hash) in profile['components'].items():
    path = root/name
    with path.open('rb') as stream:
        actual_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    actual_size = path.stat().st_size
    if (actual_size, actual_hash) != (expected_size, expected_hash):
        raise SystemExit(f'Verification failed for {name}')
    verified[name] = {'bytes': actual_size, 'sha256': actual_hash}
print(json.dumps({'revision': profile['revision'], 'components': verified}, indent=2))
