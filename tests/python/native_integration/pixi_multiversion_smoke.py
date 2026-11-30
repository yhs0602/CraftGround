"""Exercise all three installed Minecraft runtimes in one Python process."""

import os

import numpy as np

import craftground
from craftground.initial_environment_config import WorldType
from craftground.screen_encoding_modes import ScreenEncodingMode


def main():
    os.environ["CRAFTGROUND_MC262_GRAPHICS_BACKEND"] = "OPENGL"
    os.environ["CRAFTGROUND_MC263_GRAPHICS_BACKEND"] = "OPENGL"

    for version in ("1.21", "26.2", "26.3"):
        print(f"Starting Minecraft {version}", flush=True)
        env = craftground.make(
            mc_version=version,
            initial_env_config=craftground.InitialEnvironmentConfig(
                image_width=160,
                image_height=120,
                world_type=WorldType.SUPERFLAT,
                render_distance=3,
                screen_encoding_mode=ScreenEncodingMode.RAW,
            ),
            verbose_gradle=True,
        )
        try:
            observation, _ = env.reset()
            rgb = observation["rgb"]
            assert rgb.shape == (120, 160, 3), (version, rgb.shape)
            assert rgb.dtype == np.uint8, (version, rgb.dtype)
        finally:
            env.close()


if __name__ == "__main__":
    main()
