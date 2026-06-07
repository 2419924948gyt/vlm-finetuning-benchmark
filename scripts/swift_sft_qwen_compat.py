from __future__ import annotations

"""Compatibility launcher for older ms-swift + newer qwen-vl-utils.

Some ms-swift releases expect image/video constants such as IMAGE_FACTOR in
qwen_vl_utils.vision_process. Newer qwen-vl-utils builds may not expose all of
those names. This wrapper patches the missing constants before delegating to
swift's normal SFT entrypoint.
"""

from qwen_vl_utils import vision_process


DEFAULTS = {
    "IMAGE_FACTOR": 28,
    "MIN_PIXELS": 4 * 28 * 28,
    "MAX_PIXELS": 16384 * 28 * 28,
    "MAX_RATIO": 200,
    "VIDEO_MIN_PIXELS": 128 * 28 * 28,
    "VIDEO_MAX_PIXELS": 768 * 28 * 28,
    "VIDEO_TOTAL_PIXELS": 24576 * 28 * 28,
    "FRAME_FACTOR": 2,
    "FPS": 2.0,
    "FPS_MIN_FRAMES": 4,
    "FPS_MAX_FRAMES": 768,
}


for name, value in DEFAULTS.items():
    if not hasattr(vision_process, name):
        setattr(vision_process, name, value)


from swift.llm.train.sft import sft_main  # noqa: E402


if __name__ == "__main__":
    sft_main()
