"""Report local dependencies without importing the application or contacting ComfyUI."""
from importlib import import_module
import shutil
import subprocess
import sys


def main():
    failed = False
    for tool in ('ffmpeg', 'ffprobe'):
        path = shutil.which(tool)
        if path:
            result = subprocess.run([path, '-version'], capture_output=True, text=True, check=False)
            if result.returncode == 0 and result.stdout:
                print(result.stdout.splitlines()[0])
                continue
        failed = True
        print(f'{tool} unavailable. On Ubuntu run sudo apt-get install ffmpeg. On macOS run brew install ffmpeg.',
              file=sys.stderr)
    for module in ('PIL', 'yaml', 'dotenv', 'httpx'):
        try:
            import_module(module)
        except ImportError as error:
            failed = True
            print(f'{error}. Activate the local venv and run python -m pip install -e .', file=sys.stderr)
    try:
        import_module('aiohttp')
    except ImportError:
        print('Optional aiohttp missing. Install it in the client environment to collect node timing.',
              file=sys.stderr)
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
