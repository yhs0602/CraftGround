"""Run explicitly on a Mac that can launch Minecraft 1.21 with OpenGL."""

import os
import sys

import numpy as np
import pytest

import craftground
from craftground.environment.action_space import ActionSpaceVersion, no_op_v2
from craftground.initial_environment_config import WorldType
from craftground.screen_encoding_modes import ScreenEncodingMode


@pytest.mark.skipif(
    sys.platform != "darwin" or os.environ.get("CRAFTGROUND_TEST_METAL") != "1",
    reason="Opt-in live Metal test requires macOS task-port authorization",
)
@pytest.mark.parametrize(
    "shared_memory", [pytest.param(False, id="socket"), pytest.param(True, id="shmem")]
)
def test_opengl_metal_capture(shared_memory):
    import torch

    width, height = 319, 181
    env = craftground.make(
        mc_version="1.21",
        use_shared_memory=shared_memory,
        initial_env_config=craftground.InitialEnvironmentConfig(
            image_width=width,
            image_height=height,
            world_type=WorldType.SUPERFLAT,
            seed="43",
            render_distance=3,
            hud_hidden=True,
            screen_encoding_mode=ScreenEncodingMode.ZEROCOPY_TORCH,
            initial_extra_commands=[
                "difficulty peaceful",
                "time set noon",
                "weather clear",
                "gamemode creative @p",
                "fill -6 79 -6 6 79 6 smooth_stone",
                "tp @p 0.5 80 0.5 0 0",
                "fill 1 82 5 9 90 5 red_concrete",
                "fill -9 82 5 0 90 5 lime_concrete",
                "fill 1 73 5 9 81 5 blue_concrete",
                "fill -9 73 5 0 81 5 yellow_concrete",
            ],
        ),
        action_space_version=ActionSpaceVersion.V2_MINERL_HUMAN,
    )

    def rgb_pixels(obs):
        frame = obs["rgb"]
        assert not obs["full"].image
        assert len(obs["full"].ipc_handle) == 4
        assert frame.device.type == "mps"
        assert frame.dtype == torch.uint8
        assert frame.shape == (height, width, 3)
        return frame.cpu().numpy()

    def turn_and_observe(action):
        # The 1.21 client applies queued mouse input between observations.
        env.step(action)
        return env.step(no_op_v2())[0]

    try:
        env.reset()
        process = env.process
        for _ in range(100):
            obs = env.step(no_op_v2())[0]
            base_pixels = rgb_pixels(obs)
            red, green, blue, yellow = [
                np.median(base_pixels[y - 7 : y + 7, x - 7 : x + 7], axis=(0, 1))
                for y in (46, 132)
                for x in (65, 250)
            ]
            if (
                red[0] > 1.5 * max(red[1:])
                and green[1] > 1.25 * max(green[0], green[2])
                and blue[2] > 1.4 * max(blue[:2])
                and min(yellow[:2]) > 1.5 * yellow[2]
            ):
                break
        else:
            pytest.fail(f"Unexpected RGB quadrants: {red}, {green}, {blue}, {yellow}")

        yaw = obs["full"].yaw
        turn = dict(no_op_v2(), camera_yaw=45)
        reverse = dict(no_op_v2(), camera_yaw=-45)
        turned = turn_and_observe(turn)
        turned_pixels = rgb_pixels(turned)
        assert turned["full"].yaw == pytest.approx(yaw + 45, abs=2)
        assert np.mean(base_pixels != turned_pixels) > 0.15

        # Keep all frames on the GPU while subsequent actions reuse the IOSurface.
        retained = [turn_and_observe((reverse, turn)[i % 2]) for i in range(12)]
        restarted, _ = env.reset(options={"fast_reset": False})
        assert env.process is not process
        rgb_pixels(restarted)

        np.testing.assert_array_equal(rgb_pixels(obs), base_pixels)
        np.testing.assert_array_equal(rgb_pixels(turned), turned_pixels)
        references = [pixels.astype(np.int16) for pixels in (base_pixels, turned_pixels)]
        for i, frame in enumerate(retained):
            assert frame["full"].yaw == pytest.approx(yaw + 45 * (i % 2), abs=2)
            pixels = rgb_pixels(frame).astype(np.int16)
            expected, other = references[i % 2], references[1 - i % 2]
            assert np.mean(np.abs(pixels - expected)) < np.mean(np.abs(pixels - other))
    finally:
        env.close()
