"""Opt-in live check that depth observations track the rendered scene on every runtime."""

import os

import numpy as np
import pytest

import craftground
from craftground.environment.action_space import ActionSpaceVersion, no_op_v2
from craftground.initial_environment_config import WorldType
from craftground.screen_encoding_modes import ScreenEncodingMode

VERSIONS = os.environ.get(
    "CRAFTGROUND_TEST_DEPTH_VERSIONS", "1.16.5,1.21,26.2,26.3"
).split(",")


@pytest.mark.skipif(
    os.environ.get("CRAFTGROUND_TEST_DEPTH") != "1",
    reason="Opt-in live test launches Minecraft",
)
@pytest.mark.parametrize("version", VERSIONS)
def test_depth_is_not_the_cleared_far_plane(version):
    width, height = 160, 90
    env = craftground.make(
        mc_version=version,
        initial_env_config=craftground.InitialEnvironmentConfig(
            image_width=width,
            image_height=height,
            world_type=WorldType.SUPERFLAT,
            render_distance=3,
            hud_hidden=True,
            screen_encoding_mode=ScreenEncodingMode.RAW,
            requires_depth=True,
            # Look down at the ground so part of the view is close to the camera.
            initial_extra_commands=["time set noon", "tp @p ~ ~ ~ 0 45"],
        ),
        action_space_version=ActionSpaceVersion.V2_MINERL_HUMAN,
    )
    try:
        env.reset()
        for _ in range(200):
            depth = np.asarray(env.step(no_op_v2())[0]["full"].depth, dtype=np.float32)
            if depth.size and depth.min() < 0.5 and depth.max() > 1.5 * depth.min():
                break
        assert depth.size == width * height
        # Before the fix the 1.21 and 26.2 runtimes returned only the cleared far plane, a constant.
        # The spread check is relative because 26.x normalizes by its far plane, which is
        # max(render distance * 4, cloud range * 16) blocks, so nearby ground is well below 0.01.
        assert depth.min() < 0.5, (version, depth.min(), depth.max())
        assert depth.max() > 1.5 * depth.min(), (version, depth.min(), depth.max())
    finally:
        env.close()
