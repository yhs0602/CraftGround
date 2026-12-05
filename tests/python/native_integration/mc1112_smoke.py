"""Run on a desktop or an X server that can launch the LWJGL 2 client."""

import os
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
import pytest

import craftground
from craftground.environment.action_space import ActionSpaceVersion, no_op, no_op_v2
from craftground.initial_environment_config import WorldType


pytestmark = pytest.mark.skipif(
    os.environ.get("CRAFTGROUND_TEST_MC1112") != "1",
    reason="Opt-in live test launches Minecraft 1.11.2",
)


def test_mc1112_reset_step_capture_and_close():
    width, height = 159, 96  # RGB scanlines require GL_PACK_ALIGNMENT=1.
    env = craftground.make(
        mc_version="1.11.2",
        initial_env_config=craftground.InitialEnvironmentConfig(
            image_width=width,
            image_height=height,
            world_type=WorldType.SUPERFLAT,
            render_distance=3,
            hud_hidden=True,
            initial_extra_commands=["time set 6000", "weather clear"],
        ),
        action_space_version=ActionSpaceVersion.V2_MINERL_HUMAN,
        verbose_gradle=True,
        use_vglrun=os.environ.get("CRAFTGROUND_TEST_MC1112_VGL") == "1",
    )
    try:
        initial, _ = env.reset(seed=43)
        process = env.process
        runtime_processes = list(env._runtime_processes)
        run_dir = Path(env._legacy_run_dir)
        assert (run_dir / "saves" / "craftground" / "level.dat").is_file()
        frame = initial["rgb"]
        assert frame.shape == (height, width, 3)
        assert frame.dtype == np.uint8
        assert np.std(frame) > 5
        assert frame[: height // 4, :, 2].mean() > frame[-height // 4 :, :, 2].mean()

        start = initial["full"]
        sleep(0.2)  # The vanilla server would otherwise run four extra ticks.
        turned, *_ = env.step(dict(no_op_v2(), camera_yaw=45, camera_pitch=15))
        assert (turned["full"].yaw - start.yaw + 180) % 360 - 180 == pytest.approx(45)
        assert turned["full"].pitch == pytest.approx(start.pitch + 15)
        assert turned["full"].world_time == start.world_time + 1
        assert not np.array_equal(turned["rgb"], frame)

        for _ in range(12):
            moved, *_ = env.step(dict(no_op_v2(), forward=True))
        dx, dz = moved["full"].x - start.x, moved["full"].z - start.z
        assert np.hypot(dx, dz) > 0.5
        assert moved["full"].world_time == start.world_time + 13
        assert not np.array_equal(moved["rgb"], turned["rgb"])

        idle = no_op_v2()
        tick_before_burst = moved["full"].world_time
        burst_start = perf_counter()
        for tick in range(tick_before_burst + 1, tick_before_burst + 65):
            obs, *_ = env.step(idle)
            assert obs["full"].world_time == tick
        assert perf_counter() - burst_start < 3.0  # Vanilla pacing requires 3.2 s.

        # A server-side teleport must appear in the observation of the same step.
        env.add_command("tp @p ~ ~3 ~")
        lifted, *_ = env.step(idle)
        assert lifted["full"].world_time == obs["full"].world_time + 1
        assert lifted["full"].y == pytest.approx(obs["full"].y + 3, abs=0.01)
    finally:
        env.close()

    assert process.returncode == 0
    assert runtime_processes
    assert all(not child.is_running() for child in runtime_processes)
    assert not os.path.exists(run_dir)


def test_mc1112_defaults_and_fresh_reset():
    options = {"use_vglrun": True} if os.environ.get("CRAFTGROUND_TEST_MC1112_VGL") == "1" else {}
    env = craftground.make(mc_version="1.11.2", **options)
    try:
        first, _ = env.reset(seed=43)
        first_process = env.process
        first_dir = Path(env._legacy_run_dir)
        assert first["rgb"].shape == (360, 640, 3)
        action = no_op()
        action[4] = 15
        turned, *_ = env.step(action)
        assert (turned["full"].yaw - first["full"].yaw + 180) % 360 - 180 == pytest.approx(45)

        second, _ = env.reset(seed=42)
        assert second["rgb"].shape == (360, 640, 3)
        assert env.process is not first_process
        assert first_process.returncode == 0
        assert not first_dir.exists()
    finally:
        env.close()
