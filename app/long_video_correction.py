"""Versioned offline correction and verified assembly for a published selection."""
from pathlib import Path

import cv2
import numpy as np

from .long_video import fingerprint
from .long_video_execution import read
from .photometric_benchmark import benchmark
from . import photometric_correction
from .photometric_correction import ALGORITHM_VERSION, LIMITS, MIN_SAMPLES, VARIANTS
from .postprocess import DEFAULTS
from .video_media import digest

MODES = {'raw': 'V0', 'luminance': 'V1', 'boundary': 'V3', 'adaptive': 'V4',
         'adaptive-luminance': 'V6', 'poisson': 'V5'}


def correct(execution, output, selection_sha, mode='raw', truth=None):
    selection = execution.root / 'selected-frames.json'
    if digest(selection) != selection_sha:
        raise ValueError('Published selection checksum differs')
    key = MODES[mode]
    truth_hashes = {str(row['frame_id']): digest(truth / f'{row["frame_id"]}.png')
                    for row in execution.plan['frames']} if truth is not None else {}
    identity = {'plan_sha256': execution.plan_hash, 'selection_sha256': selection_sha,
                'mode': mode, 'algorithm_version': ALGORITHM_VERSION,
                'implementation_sha256': digest(Path(photometric_correction.__file__)),
                'parameters': {'limits_lab': LIMITS.tolist(), 'minimum_samples': MIN_SAMPLES, 'poisson': DEFAULTS['poisson'],
                               'numpy': np.__version__, 'opencv': cv2.__version__}}
    version = fingerprint(identity)
    evaluation = fingerprint(truth_hashes)
    destination = output.resolve() / f'{mode}-{version[:16]}' / evaluation[:16]
    if destination.resolve().is_relative_to(execution.video.resolve()):
        raise ValueError('Keep correction outputs outside the accepted video directory')
    labels = {'V0': VARIANTS['V0'], key: VARIANTS[key] if key != 'V6' else 'Adaptive luminance fallback'}
    run = {'correction': identity, 'correction_id': version, 'evaluation_truth': truth_hashes}
    if destination.exists():
        receipt = read(destination / 'correction.json')
        if receipt['identity'] != run or read(selection)['frames'] != execution.final_frames():
            raise ValueError('Correction receipt differs from the verified selection')
        if any(digest(Path(path)) != value for path, value in receipt['inputs'].items()):
            raise ValueError('Correction input changed')
        for name, expected in receipt['outputs'].items():
            file = (destination / name).resolve()
            if not file.is_relative_to(destination) or digest(file) != expected:
                raise ValueError(f'Correction artifact changed: {name}')
        if 'review.html' not in receipt['outputs'] or 'benchmark.json' not in receipt['outputs']:
            raise ValueError('Correction receipt is incomplete')
        report = destination / 'review.html'
    else:
        report = benchmark(execution, destination, selection_sha, truth, labels=labels, identity=run)
    return {'correction_id': version, 'mode': mode, 'report': str(report),
            'receipt': str(destination / 'correction.json'), 'metrics': str(destination / 'benchmark.json')}
