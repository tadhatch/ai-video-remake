"""Command-line entry for the experimental native video adapter."""
from pathlib import Path

from .cuda_video import thermal_threshold


def register(commands):
    parser = commands.add_parser('video-native', help='Run an isolated local Wan VACE clip job')
    parser.add_argument('project')
    parser.add_argument('name')
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--models', required=True, type=Path)
    parser.add_argument('--backend-pid', type=int)
    parser.add_argument('--cuda-telemetry')
    parser.add_argument('--cuda-min-available-mib', type=int)
    parser.add_argument('--cuda-max-paging-mib', type=int)
    parser.add_argument('--max-temperature-c', type=thermal_threshold, help='CUDA stop threshold, 83–85°C (default 83°C)')
    parser.add_argument('--comfy-revision', required=True)
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--mask-manifest', type=Path, help='Opt in to source-resolution masked restoration')
    parser.add_argument('--reference-image', type=Path, help='Optional local PNG or JPEG for Wan VACE conditioning')
    parser.add_argument('--strategy', choices=('full-frame', 'regional'), default='full-frame')
    parser.add_argument('--context-padding', type=int, default=32, help='Regional context in source pixels')
    parser.add_argument('--conditioning-mask-expansion', type=int, default=0, help='Inference-only source-pixel dilation')
    parser.add_argument('--dry-run', action='store_true', help='Plan masked inference without a backend or checkpoints')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--length', type=int, default=5)
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--height', type=int, default=144)
    parser.add_argument('--fps', default='12')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--timeout', type=int, default=1200)
