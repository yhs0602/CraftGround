"""Run explicitly with pytest on a machine that can launch the Minecraft client."""

import ctypes
import math
import os
import sys
import threading

import numpy as np
import pytest

import craftground
from craftground import protocol_version
from craftground.environment.action_space import ActionSpaceVersion, no_op_v2
from craftground.environment.observation_converter import (
    METAL_RGBA_ENV,
    METAL_RGBA_HANDLE_PREFIX,
)
from craftground.environment.vulkan_cuda import DIRECT_BUFFER_HANDLE
from craftground.initial_environment_config import Difficulty, WorldType
from craftground.screen_encoding_modes import ScreenEncodingMode


TRANSPORTS = [
    pytest.param(False, id="socket"),
    pytest.param(
        True,
        id="shmem",
        marks=pytest.mark.skipif(os.name != "posix", reason="POSIX shared memory"),
    ),
]


def _enable_vulkan_feature(monkeypatch, feature):
    options = os.environ.get("JAVA_TOOL_OPTIONS", "")
    monkeypatch.setenv(
        "JAVA_TOOL_OPTIONS", f"{options} -Dcraftground.{feature}=true".strip()
    )


@pytest.mark.skipif(
    sys.platform != "linux" or os.environ.get("CRAFTGROUND_TEST_CUDA") != "1",
    reason="Opt-in CUDA test requires a Linux NVIDIA GPU",
)
@pytest.mark.parametrize("shared_memory", TRANSPORTS)
def test_vulkan_cuda_import_failure_falls_back(shared_memory, monkeypatch):
    import craftground.craftground_native as native

    if os.environ.get("CRAFTGROUND_MC263_GRAPHICS_BACKEND", "VULKAN").upper() != "VULKAN":
        pytest.skip("Fallback test requires Vulkan")
    monkeypatch.setenv("CRAFTGROUND_MC263_GRAPHICS_BACKEND", "VULKAN")
    monkeypatch.setenv("CRAFTGROUND_VULKAN_CUDA_DIRECT", "1")
    _enable_vulkan_feature(monkeypatch, "enableCudaInterop")
    env = craftground.make(
        mc_version="26.3",
        use_shared_memory=shared_memory,
        initial_env_config=craftground.InitialEnvironmentConfig(
            image_width=160,
            image_height=120,
            world_type=WorldType.SUPERFLAT,
            render_distance=3,
            screen_encoding_mode=ScreenEncodingMode.ZEROCOPY_TORCH,
        ),
        action_space_version=ActionSpaceVersion.V2_MINERL_HUMAN,
    )
    rejected_processes = []

    def reject_import(*_):
        rejected_processes.append(env.process)
        raise RuntimeError("Injected Vulkan CUDA import failure")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(native, "cuda_tensor_from_vulkan_buffer", reject_import)
            obs, _ = env.reset()
        (rejected_process,) = rejected_processes
        assert rejected_process.poll() is not None
        assert env.process is not rejected_process

        stepped, *_ = env.step(no_op_v2())
        restarted, _ = env.reset(options={"fast_reset": False})
        for frame in (obs, stepped, restarted):
            assert len(frame["full"].ipc_handle) == 68
            assert not frame["full"].image
            assert frame["rgb"].device.type == "cuda"
            assert frame["rgb"].shape == (120, 160, 3)
    finally:
        env.close()


def _step_with_pending_cuda_read(env, stream, action, next_action, monkeypatch):
    import torch

    callback_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
    launch_host_func = ctypes.CDLL("libcuda.so.1").cuLaunchHostFunc
    launch_host_func.argtypes = [ctypes.c_void_p, callback_type, ctypes.c_void_p]
    launch_host_func.restype = ctypes.c_int
    release = threading.Event()

    @callback_type
    def block_stream(_):
        release.wait(10)

    try:
        with torch.cuda.stream(stream):
            assert launch_host_func(stream.cuda_stream, block_stream, None) == 0
            previous_frame = env.step(action)[0]

        read_finished = env.observation_converter._cuda_read_finished
        synchronize = read_finished.synchronize
        send_action = env.ipc.send_action
        reference = None

        # Release the stream when step reaches the fence, then let CUDA wait normally.
        def unblock_and_synchronize():
            assert not read_finished.query(), "Expected the earlier CUDA read to be pending"
            release.set()
            synchronize()

        def send_after_read(*args, **kwargs):
            nonlocal reference
            assert read_finished.query(), (
                "Sent the next action before the earlier CUDA read finished"
            )
            reference = previous_frame["rgb"].cpu().numpy()
            return send_action(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(read_finished, "synchronize", unblock_and_synchronize)
            patch.setattr(env.ipc, "send_action", send_after_read)
            next_frame = env.step(next_action)[0]
    finally:
        release.set()
        stream.synchronize()
    assert reference is not None
    np.testing.assert_array_equal(previous_frame["rgb"].cpu().numpy(), reference)
    return previous_frame, next_frame


@pytest.mark.parametrize("shared_memory", TRANSPORTS)
def test_retry_after_rejected_handshake(shared_memory, monkeypatch):
    env = craftground.make(
        mc_version="26.3",
        use_shared_memory=shared_memory,
        initial_env_config=craftground.InitialEnvironmentConfig(
            image_width=160,
            image_height=120,
            world_type=WorldType.SUPERFLAT,
            render_distance=3,
        ),
        action_space_version=ActionSpaceVersion.V2_MINERL_HUMAN,
    )
    port = env.ipc.port
    try:
        with monkeypatch.context() as patch:
            patch.setattr(
                protocol_version,
                "CRAFTGROUND_PROTOCOL_VERSION",
                protocol_version.CRAFTGROUND_PROTOCOL_VERSION + 1,
            )
            with pytest.raises(protocol_version.ProtocolVersionMismatchError):
                env.reset()
        assert env.process is None and env.server_event is None
        obs, _ = env.reset()
        assert env.ipc.port == port
        assert obs["rgb"].shape == (120, 160, 3)
        assert env.step(no_op_v2())[0]["full"].health > 0
    finally:
        env.close()


@pytest.mark.parametrize(
    "mode,stereo", [(ScreenEncodingMode.RAW, False), (ScreenEncodingMode.PNG, True)]
)
@pytest.mark.parametrize("shared_memory", TRANSPORTS)
def test_installed_runtime(mode, stereo, shared_memory):
    width, height = 320, 240
    commands = ["difficulty peaceful"]
    if stereo:
        commands.extend(
            [
                "time set noon",
                "fill -6 79 -6 6 79 8 smooth_stone",
                "tp @p 0.5 80 0.5 0 0",
                "fill -6 80 6 6 85 6 white_concrete",
                "setblock 0 81 3 red_concrete",
            ]
        )
    config = craftground.InitialEnvironmentConfig(
        image_width=width,
        image_height=height,
        seed="43",
        world_type=WorldType.SUPERFLAT,
        difficulty=Difficulty.PEACEFUL,
        initial_extra_commands=commands,
        mined_stat_keys=["stone", "minecraft:stone"],
        misc_stat_keys=["jump", "minecraft:jump"],
        render_distance=3,
        hud_hidden=True,
        requires_depth=True,
        eye_distance=0.15 if stereo else 0.0,
        screen_encoding_mode=mode,
    )
    env = craftground.make(
        mc_version="26.3",
        use_shared_memory=shared_memory,
        initial_env_config=config,
        action_space_version=ActionSpaceVersion.V2_MINERL_HUMAN,
    )
    try:
        obs, _ = env.reset()
        for stats, key in (
            (obs["full"].mined_statistics, "stone"),
            (obs["full"].misc_statistics, "jump"),
        ):
            assert set(stats) == {key, f"minecraft:{key}"}
            assert stats[key] == stats[f"minecraft:{key}"]
        # Let spawn chunks reach the renderer before checking scene geometry.
        for _ in range(100):
            obs = env.step(no_op_v2())[0]
            if len(obs["full"].depth) and np.ptp(obs["full"].depth) > 0:
                break

        if stereo:
            # At yaw zero the red block is centered ahead of the player. Both
            # edges of its face should appear farther right in the left eye.
            for _ in range(100):
                obs = env.step(no_op_v2())[0]
                edges = []
                for image in (obs["rgb"], obs["rgb_2"]):
                    red, green, blue = image[:, :, height // 2].astype(int)
                    xs = np.flatnonzero((red > 2 * green) & (red > 2 * blue))
                    if xs.size:
                        edges.append((xs[0], xs[-1]))
                if len(edges) == 2:
                    break
            assert len(edges) == 2, "Red block missing from stereo view"
            left, right = edges
            assert left[0] > right[0] and left[1] > right[1], (left, right)

        start = obs["full"]
        frame = obs["rgb"].copy()
        obs = env.step(dict(no_op_v2(), camera_yaw=30))[0]
        yaw_change = (obs["full"].yaw - start.yaw + 180) % 360 - 180
        assert yaw_change == pytest.approx(30, abs=2)
        assert np.mean(frame != obs["rgb"]) > 0.005
        if stereo:
            assert obs["rgb"].shape == obs["rgb_2"].shape
            assert np.any(obs["rgb"] != obs["rgb_2"])
        else:
            assert obs["rgb"].shape == (height, width, 3)

        for _ in range(12):
            obs = env.step(dict(no_op_v2(), forward=True))[0]
        end = obs["full"]
        assert math.hypot(end.x - start.x, end.z - start.z) > 0.3
        depth = np.asarray(end.depth)
        assert depth.size == width * height
        assert np.isfinite(depth).all() and np.ptp(depth) > 0

        reset_obs, _ = env.reset(options={"extra_commands": ["tp @p 5.5 85 5.5 0 0"]})
        assert (reset_obs["full"].x, reset_obs["full"].z) == pytest.approx((5.5, 5.5))
        first = env.step(dict(no_op_v2(), camera_yaw=30))[0]["full"]
        assert first.yaw == pytest.approx(30, abs=2)
        assert reset_obs["rgb"].shape == frame.shape
        assert env.step(no_op_v2())[0]["rgb"].shape == frame.shape
        if shared_memory:
            # A command batch can exceed the space used by the initial config.
            env.add_commands(["time set noon"] * 128 + ["tp @p 10 80 10"])
            for _ in range(12):
                full = env.step(no_op_v2())[0]["full"]
                if abs(full.x - 10) < 1 and abs(full.z - 10) < 1:
                    break
            assert abs(full.x - 10) < 1 and abs(full.z - 10) < 1
            obs, _ = env.reset(options={"fast_reset": False})
            assert obs["rgb"].shape == frame.shape
    finally:
        env.close()


@pytest.mark.parametrize(
    "mode,tensor_device",
    [
        (ScreenEncodingMode.RAW, None),
        (ScreenEncodingMode.PNG, None),
        pytest.param(
            ScreenEncodingMode.ZEROCOPY_TORCH,
            "mps",
            id="metal",
            marks=pytest.mark.skipif(
                sys.platform != "darwin" or os.environ.get("CRAFTGROUND_TEST_METAL") != "1",
                reason="Opt-in live Metal test requires macOS task-port authorization",
            ),
        ),
        pytest.param(
            ScreenEncodingMode.ZEROCOPY_JAX,
            "mps" if sys.platform == "darwin" else "cuda",
            id="jax",
            marks=pytest.mark.skipif(
                os.environ.get("CRAFTGROUND_TEST_JAX") != "1",
                reason="Opt-in JAX test requires native GPU capture",
            ),
        ),
        pytest.param(
            ScreenEncodingMode.ZEROCOPY_TORCH,
            "cuda",
            id="cuda",
            marks=pytest.mark.skipif(
                sys.platform != "linux" or os.environ.get("CRAFTGROUND_TEST_CUDA") != "1",
                reason="Opt-in CUDA test requires a Linux NVIDIA GPU",
            ),
        ),
    ],
)
@pytest.mark.parametrize("shared_memory", TRANSPORTS)
def test_block_interaction_and_frame_orientation(
    mode, tensor_device, shared_memory, monkeypatch
):
    if tensor_device:
        backend = "VULKAN"
        if tensor_device == "cuda":
            backend = os.environ.get("CRAFTGROUND_MC263_GRAPHICS_BACKEND", backend).upper()
        monkeypatch.setenv("CRAFTGROUND_MC263_GRAPHICS_BACKEND", backend)
        if backend == "VULKAN":
            flag = "enableMetalObjects" if tensor_device == "mps" else "enableCudaInterop"
            _enable_vulkan_feature(monkeypatch, flag)

    direct_cuda = (
        mode == ScreenEncodingMode.ZEROCOPY_TORCH
        and tensor_device == "cuda"
        and backend == "VULKAN"
        and os.environ.get("CRAFTGROUND_VULKAN_CUDA_DIRECT") != "0"
    )
    width, height = 319, 181
    config = craftground.InitialEnvironmentConfig(
        image_width=width,
        image_height=height,
        world_type=WorldType.SUPERFLAT,
        seed="43",
        render_distance=3,
        hud_hidden=True,
        request_raycast=True,
        requires_depth=True,
        screen_encoding_mode=mode,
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
            "setblock 0 81 3 poplar_planks",
        ],
    )
    env = craftground.make(
        mc_version="26.3",
        use_shared_memory=shared_memory,
        initial_env_config=config,
        action_space_version=ActionSpaceVersion.V2_MINERL_HUMAN,
    )

    def target(obs):
        block = obs["full"].raycast_result.target_block
        return block.translation_key, block.x, block.y, block.z

    def depth_at(obs, x):
        depth = np.asarray(obs["full"].depth).reshape(height, width)
        return np.median(depth[88:93, x - 2 : x + 3])

    def rgb_pixels(obs):
        frame = obs["rgb"]
        if mode == ScreenEncodingMode.ZEROCOPY_JAX:
            import jax

            assert isinstance(frame, jax.Array)
            return np.asarray(frame)
        if tensor_device:
            assert frame.device.type == tensor_device
            return frame.cpu().numpy()
        return frame.transpose(2, 1, 0) if mode == ScreenEncodingMode.PNG else frame

    def check_scene():
        plank = ("block.minecraft.poplar_planks", 0, 81, 3)
        # Facing +Z at z=0.5, the plank face is 2.5 blocks away and the wall is 4.5.
        distance_ratio = 4.5 / 2.5
        for _ in range(100):
            obs = env.step(no_op_v2())[0]
            near = depth_at(obs, width // 2)
            expected_far = pytest.approx(near * distance_ratio, rel=0.03)
            if target(obs) == plank and near > 0 and depth_at(obs, 65) == expected_far:
                break
        else:
            pytest.fail(f"Plank or wall missing from raycast/depth: {target(obs)}, {near}")

        obs = env.step(dict(no_op_v2(), attack=True))[0]
        wall = ("block.minecraft.yellow_concrete", 0, 81, 5)
        for _ in range(100):
            if target(obs) == wall:
                break
            obs = env.step(no_op_v2())[0]
        assert target(obs) == wall

        # The raycast can see the wall before the chunk mesh is ready.
        for _ in range(100):
            obs = env.step(no_op_v2())[0]
            rgb = rgb_pixels(obs)
            assert rgb.shape == (height, width, 3)
            red, green, blue, yellow = [
                np.median(rgb[y - 7 : y + 7, x - 7 : x + 7], axis=(0, 1))
                for y in (46, 132)
                for x in (65, 250)
            ]
            if (
                red[0] > 1.5 * max(red[1:])
                and green[1] > 1.25 * max(green[0], green[2])
                and blue[2] > 1.4 * max(blue[:2])
                and min(yellow[:2]) > 2 * yellow[2]
                and depth_at(obs, width // 2) == expected_far
            ):
                break
        else:
            pytest.fail(f"Unexpected quadrant colors: {red}, {green}, {blue}, {yellow}")

        if tensor_device:
            yaw = obs["full"].yaw
            action = dict(no_op_v2(), camera_yaw=30)
            if direct_cuda:
                import torch

                stream = torch.cuda.Stream(device=obs["rgb"].device)
                # Warm up the stream's tensor allocator before blocking it.
                with torch.cuda.stream(stream):
                    env.step(no_op_v2())
                env.step(no_op_v2())
                reverse = dict(no_op_v2(), camera_yaw=-30)
                obs, next_frame = _step_with_pending_cuda_read(
                    env, stream, action, reverse, monkeypatch
                )
                assert obs["full"].ipc_handle == DIRECT_BUFFER_HANDLE
                assert not obs["full"].image
                assert next_frame["full"].yaw == pytest.approx(yaw, abs=2)
            else:
                obs = env.step(action)[0]
            assert (obs["full"].yaw - yaw + 180) % 360 - 180 == pytest.approx(30, abs=2)
            turned_pixels = rgb_pixels(obs)
            assert np.mean(rgb != turned_pixels) > 0.005

            if tensor_device == "mps":
                handle = obs["full"].ipc_handle
                if os.environ.get(METAL_RGBA_ENV, "1") == "1":
                    assert handle.startswith(METAL_RGBA_HANDLE_PREFIX)
                    assert len(handle) == len(METAL_RGBA_HANDLE_PREFIX) + 4
                else:
                    assert len(handle) == 4
                assert not obs["full"].image

                reverse = dict(no_op_v2(), camera_yaw=-30)
                # Retain the frames without a pixel read between actions.
                frames = [
                    env.step(reverse if i % 2 == 0 else action)[0]
                    for i in range(12)
                ]
                references = [pixels.astype(np.int16) for pixels in (rgb, turned_pixels)]
                for i, frame in enumerate(frames):
                    assert frame["full"].yaw == pytest.approx(yaw + 30 * (i % 2), abs=2)
                    pixels = rgb_pixels(frame).astype(np.int16)
                    expected, other = references[i % 2], references[1 - i % 2]
                    assert np.mean(np.abs(pixels - expected)) < np.mean(np.abs(pixels - other))
                return obs, turned_pixels

    try:
        env.reset()
        retained = check_scene()
        if tensor_device:
            env.reset(options={"fast_reset": False})
            check_scene()
            if retained is not None:
                old_observation, old_pixels = retained
                np.testing.assert_array_equal(rgb_pixels(old_observation), old_pixels)
    finally:
        env.close()
