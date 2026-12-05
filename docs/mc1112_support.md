# Minecraft 1.11.2 support

The Legacy Fabric runtime in CraftGround 2.9.2 runs the Minecraft version used by MineRL 0.4.4. It uses the regular CraftGround API and action spaces.

## Install and run

Set `JAVA_HOME` to a JDK 21 installation. The Gradle wrapper downloads Minecraft,
mappings and dependencies on the first launch. On Apple Silicon, use an ARM64
JDK. Legacy Loom supplies ARM64 LWJGL natives. On Linux, use an X11 display with
OpenGL and XRandR. A headless machine can use Xvfb, with the `xrandr` program on
`PATH` (Ubuntu package `x11-xserver-utils`).

```bash
python -m pip install 'craftground[mc1112]==2.9.2'
```

From a checkout, install both packages together.

```bash
python -m pip install ./minecraft/mc1112 '.[mc1112]'
```

```python
import craftground
from craftground.environment.action_space import no_op

env = craftground.make(mc_version="1.11.2")
try:
    observation, _ = env.reset(seed=43)
    action = no_op()
    action[0] = 1  # Move forward
    action[4] = 15  # Turn 45 degrees
    observation, reward, terminated, truncated, info = env.step(action)
    print(observation["rgb"].shape)
finally:
    env.close()
```

## Runtime behavior

- Observations include one RAW RGB frame as an `H × W × 3` NumPy array, player
  position and pose, health, hunger, experience, and world time. The runtime uses
  local TCP and CPU framebuffer readback.
- Each action advances one client and integrated server tick. Once the world
  is ready, action arrival replaces the server's 50 ms tick wait. The server
  stays parked between actions. Each reset starts a fresh world and accepts
  a seed and `options["extra_commands"]`. Commands use Minecraft 1.11.2 syntax.
  The run directory is removed on close by default.
- The available world types are default, superflat, large biomes, and amplified.
  The runtime supports the base observation fields above. Depth, LiDAR,
  stereo, shared memory, and zero-copy are outside this runtime's feature set.

## Smoke test

The smoke test lives in the repository and needs `pytest`. Run it from the
root of a checkout:

```bash
pip install pytest
CRAFTGROUND_TEST_MC1112=1 python -m pytest -s tests/python/native_integration/mc1112_smoke.py
```

For a headless X11 session, run the same command under `xvfb-run -a`.
To test GPU rendering with VirtualGL's EGL backend, set `VGL_DISPLAY=egl` and
`CRAFTGROUND_TEST_MC1112_VGL=1` for the smoke test.
