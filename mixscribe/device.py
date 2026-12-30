"""What this machine computes on: Apple's graphics chip, an NVIDIA card, or the processor alone."""
import sys

import mlx.core as mx

GPU = mx.default_device() == mx.gpu
HALF = mx.float16 if GPU else mx.float32  # a processor has no fast half precision
if sys.platform != "darwin" and not GPU:
    from . import processor
    processor.quicken()
