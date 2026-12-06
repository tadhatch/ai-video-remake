"""Provider identity and capability checks, independent of machine placement."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Capabilities:
    image_generation: bool = False
    inpainting: bool = False
    video_to_video: bool = False
    mask_conditioning: bool = False
    asynchronous: bool = False
    cancellation: bool = False
    recovery: bool = False
    reference_conditioning: bool = False

    def require(self, *operations):
        missing = [operation for operation in operations if not getattr(self, operation, False)]
        if missing:
            raise ValueError('Provider does not support: ' + ', '.join(missing))
