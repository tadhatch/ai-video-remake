"""Acquire and verify the one approved Phase 6G.2 checkpoint."""
import hashlib
import json

from app.semantic_trial import MODEL, REPO, REVISION, SUITE, TOTAL, WEIGHT_HASH
from urllib.request import urlopen
from huggingface_hub import snapshot_download
def acquire():
    manifest = json.load(urlopen(
        f'https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true', timeout=20))
    if manifest['sha'] != REVISION:
        raise ValueError('Repository metadata does not match the pinned revision')
    files = [file for file in manifest['siblings'] if file['rfilename'] == 'README.md'
             or file['rfilename'].endswith(('.safetensors', '.json', '.jinja', '.txt'))]
    weight = next(file for file in files if file['rfilename'] == 'model.safetensors')
    if sum(file['size'] for file in files) != TOTAL or weight['lfs']['sha256'] != WEIGHT_HASH:
        raise ValueError('Repository manifest differs from the approved checkpoint')
    snapshot_download(REPO, revision=REVISION, local_dir=MODEL,
                      allow_patterns=[file['rfilename'] for file in files], max_workers=2)
    verified = {}
    for file in files:
        path = MODEL/file['rfilename']
        if not path.is_file() or path.is_symlink() or path.stat().st_nlink != 1 or path.stat().st_size != file['size']:
            raise ValueError(f'Unexpected model file: {path}')
        with path.open('rb') as stream:
            if 'lfs' in file:
                sha = hashlib.file_digest(stream, 'sha256').hexdigest()
                if sha != file['lfs']['sha256']:
                    raise ValueError(f'Model LFS checksum mismatch: {path}')
            else:
                data = stream.read()
                blob = hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
                if blob != file['blobId']:
                    raise ValueError(f'Model blob checksum mismatch: {path}')
                sha = hashlib.sha256(data).hexdigest()
        verified[path.name] = {'bytes': file['size'], 'sha256': sha}
    with (SUITE/'model-provenance.json').open('x') as output:
        json.dump({'repository': REPO, 'revision': REVISION, 'files': verified,
                   'total_bytes': TOTAL}, output, indent=2)


if __name__ == '__main__':
    acquire()
