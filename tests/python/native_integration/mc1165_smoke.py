"""Run explicitly on a machine that can launch Minecraft 1.16.5 (legacy OpenGL 2.1)."""

import os
import sys

import numpy as np
import pytest

import craftground
from craftground.environment.action_space import ActionSpaceVersion, no_op_v2
from craftground.initial_environment_config import WorldType
from craftground.screen_encoding_modes import ScreenEncodingMode

ENCODING_MODES = [
    pytest.param(ScreenEncodingMode.RAW, id="raw"),
    pytest.param(ScreenEncodingMode.PNG, id="png"),
]
if sys.platform == "darwin" and os.environ.get("CRAFTGROUND_TEST_METAL") == "1":
    ENCODING_MODES.append(pytest.param(ScreenEncodingMode.ZEROCOPY_TORCH, id="metal"))


def pixels(obs):
    frame = obs["rgb"]
    if hasattr(frame, "cpu"):
        frame = frame.cpu().numpy()
    frame = np.asarray(frame)
    # PNG observations are (channels, width, height).
    return frame.transpose(2, 1, 0) if frame.shape[0] == 3 else frame


@pytest.mark.skipif(
    os.environ.get("CRAFTGROUND_TEST_MC1165") != "1",
    reason="Opt-in live test launches Minecraft 1.16.5",
)
@pytest.mark.parametrize("encoding_mode", ENCODING_MODES)
def test_mc1165_capture_depth_and_fast_reset(encoding_mode):
    width, height = 320, 180
    env = craftground.make(
        mc_version="1.16.5",
        initial_env_config=craftground.InitialEnvironmentConfig(
            image_width=width,
            image_height=height,
            world_type=WorldType.SUPERFLAT,
            seed="43",
            render_distance=3,
            hud_hidden=True,
            screen_encoding_mode=encoding_mode,
            requires_depth=True,
            initial_extra_commands=[
                "time set noon",
                "weather clear",
                "gamemode creative @p",
                "tp @p 0.5 4 0.5 0 0",
            ],
        ),
        action_space_version=ActionSpaceVersion.V2_MINERL_HUMAN,
    )
    try:
        obs, _ = env.reset()
        # Spawn is not at the origin, so wait for the chunks around the teleport target to render:
        # sky above, grass below.
        for _ in range(300):
            obs = env.step(no_op_v2())[0]
            frame = pixels(obs)
            if frame[: height // 4].mean() > frame[-height // 4 :].mean() + 30:
                break
        else:
            pytest.fail("Terrain never rendered below the horizon")
        assert frame.shape == (height, width, 3)
        assert frame.dtype == np.uint8

        depth = np.asarray(obs["full"].depth, dtype=np.float32)
        assert depth.size == width * height
        # The ground is closer than the cleared far plane.
        assert depth.min() < 0.9 < depth.max()

        yaw = obs["full"].yaw
        env.step(dict(no_op_v2(), camera_yaw=45))
        turned = env.step(no_op_v2())[0]
        assert turned["full"].yaw == pytest.approx(yaw + 45, abs=2)

        env.reset()
        for _ in range(60):
            obs = env.step(no_op_v2())[0]
        assert not obs["full"].is_dead
        assert (obs["full"].x, obs["full"].y, obs["full"].z) == (0.5, 4.0, 0.5)
    finally:
        env.close()
