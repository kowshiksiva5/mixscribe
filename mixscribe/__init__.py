import os

if os.environ.get("MIXSCRIBE_DEVICE") == "cpu":  # every engine starts through here: leave the graphics card alone
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
