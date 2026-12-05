"""Run directly on a machine that can launch the Minecraft 1.21 OpenGL client."""

import os
from pathlib import Path

import numpy as np

import craftground
from craftground.environment.action_space import no_op
from craftground.initial_environment_config import WorldType
from craftground.screen_encoding_modes import ScreenEncodingMode


def check_audio(capture_enabled):
    os.environ["CRAFTGROUND_AUDIO_LOOPBACK"] = str(int(capture_enabled))
    env = craftground.make(
        mc_version="1.21",
        env_path=str(Path(__file__).resolve().parents[3] / "minecraft" / "mc121"),
        initial_env_config=craftground.InitialEnvironmentConfig(
            image_width=160,
            image_height=120,
            world_type=WorldType.SUPERFLAT,
            render_distance=3,
            screen_encoding_mode=ScreenEncodingMode.RAW,
            initial_extra_commands=["difficulty peaceful", "weather clear"],
        ),
        verbose_gradle=True,
    )
    try:
        observation, _ = env.reset()
        assert observation["full"].HasField("audio_waveform") == capture_enabled
        if not capture_enabled:
            return

        def next_peak():
            full = env.step(no_op())[0]["full"]
            assert full.HasField("audio_waveform")
            audio = full.audio_waveform
            assert (audio.sample_rate, audio.channels, audio.bits_per_sample) == (
                44100,
                2,
                16,
            )
            assert audio.num_samples == 2205
            assert audio.timestamp_ticks == full.world_time
            samples = np.frombuffer(audio.pcm_data, dtype="<i2").reshape(2205, 2)
            return np.abs(samples.astype(np.int32)).max()

        env.add_command("stopsound @p")
        quiet_peak = min(next_peak() for _ in range(10))
        env.add_command(
            "execute at @p run playsound minecraft:block.note_block.harp master @p ~ ~ ~ 1 1"
        )
        sound_peak = max(next_peak() for _ in range(30))
        assert sound_peak > max(100, 4 * quiet_peak), (quiet_peak, sound_peak)
        print(f"PCM peak before playback: {quiet_peak}, during playback: {sound_peak}")
    finally:
        env.close()


if __name__ == "__main__":
    check_audio(capture_enabled=True)
    check_audio(capture_enabled=False)
