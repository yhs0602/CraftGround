# CraftGround - Reinforcement Learning Environment for Minecraft
[![Wheels (All))](https://github.com/yhs0602/CraftGround/actions/workflows/publish-upload.yml/badge.svg)](https://github.com/yhs0602/CraftGround/actions/workflows/publish-upload.yml)
[![Python package](https://github.com/yhs0602/CraftGround/actions/workflows/python-ci.yml/badge.svg)](https://github.com/yhs0602/CraftGround/actions/workflows/python-ci.yml)
[![CMake Build](https://github.com/yhs0602/CraftGround/actions/workflows/cmake-build.yml/badge.svg)](https://github.com/yhs0602/CraftGround/actions/workflows/cmake-build.yml)
[![Gradle Build](https://github.com/yhs0602/CraftGround/actions/workflows/gradle.yml/badge.svg)](https://github.com/yhs0602/CraftGround/actions/workflows/gradle.yml)
<!-- [![Coverage Badge](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/yhs0602/8497c0c395a8d6b18d1e81f05ff57dba/raw/craftground__heads_main.json)]() -->
![Static Badge](https://img.shields.io/badge/Minecraft-1.11.2%20%7C%201.16.5%20%7C%201.21.0%20%7C%2026.2%20%7C%2026.3-green)
![Static Badge](https://img.shields.io/badge/CraftGround-2.9.2-blue)

<img src="docs/craftground.webp" alt="CraftGround_Logo" width="50%"/>


[![Hits](https://hits.seeyoufarm.com/api/count/incr/badge.svg?url=https%3A%2F%2Fgithub.com%2Fyhs0602%2FMinecraftRL)](https://github.com/yhs0602/MinecraftRL)

**CraftGround** provides a lightweight and customizable environment for reinforcement learning experiments using Minecraft.

CraftGround supports Minecraft 1.21.0 (default), 1.11.2, 1.16.5, 26.2, and 26.3. See [Minecraft 1.11.2 support](docs/mc1112_support.md) (MineRL 0.4.4), [Minecraft 1.16.5 support](docs/mc1165_support.md) (MineRL 1.0), [Minecraft 26.3 installation and capture modes](docs/mc263_support.md), and [Minecraft 26.2 & Vulkan Support](docs/mc262_vulkan_support.md).

---

- [Installation](#installation)
  - [Quick start (Pixi)](#quick-start-pixi)
  - [Quick start (conda / mamba)](#quick-start-conda--mamba)
  - [Quick start (Ubuntu based systems)](#quick-start-ubuntu-based-systems)
  - [Install development version](#install-development-version)
- [Run your first experiment](#run-your-first-experiment)
  - [Example repositories](#example-repositories)
  - [Example code](#example-code)
  - [Game audio observations](#game-audio-observations)
- [Environment Specifications](#environment-specifications)
  - [How to execute minecraft command in a gymnasium wrapper?](#how-to-execute-minecraft-command-in-a-gymnasium-wrapper)
- [Technical Details](#technical-details)
- [License and Acknowledgements](#license-and-acknowledgements)
  - [Devaju font license](#devaju-font-license)
  - [Gamma Utils](#gamma-utils)
  - [Fabric-Carpet](#fabric-carpet)
- [Development / Customization](#development--customization)

---

## Installation
### Quick start (Pixi)

The Pixi environment supports Linux x86_64 and Apple Silicon Macs. On macOS,
install the Xcode Command Line Tools with `xcode-select --install` to provide
the compiler and SDK for the native builds. With
[Pixi](https://pixi.prefix.dev/latest/installation/) installed, run these commands
from a CraftGround checkout.

```sh
pixi install --locked
pixi run python
```

The environment builds CraftGround and the 1.16.5, 1.21, 26.2, and 26.3 runtimes from the checkout and installs PyTorch from PyPI. Select a runtime with `craftground.make(mc_version="26.3")` or use `"1.21"`, `"1.16.5"`, or `"26.2"`. [Install the 1.11.2 runtime](docs/mc1112_support.md#install-and-run) to use `mc_version="1.11.2"`.

Use a working graphics display to launch Minecraft. On a Mac with an active
desktop session, run `pixi run --locked smoke-multiversion` to check 1.16.5, 1.21, 26.2, and 26.3. On a headless Ubuntu host with Xvfb and Mesa's OpenGL and Vulkan drivers
installed, use the following command. Minecraft 26.3 uses Vulkan under Xvfb.

```sh
LIBGL_ALWAYS_SOFTWARE=1 CRAFTGROUND_MC263_GRAPHICS_BACKEND=VULKAN \
  xvfb-run -a pixi run --locked smoke-multiversion
```

First launch needs network access for Gradle and Minecraft downloads and can
build native code. Gradle also downloads JDK 25 for 26.2 and 26.3 when a matching
JDK is unavailable.

### Quick start (conda / mamba)
```bash
conda create -n my_experiment_env python=3.11
conda activate my_experiment_env
conda install conda-forge::openjdk=21 conda-forge::cmake conda-forge::glew-dev conda-forge::libpng conda-forge::libzlib conda-forge::libopengl conda-forge::libflite
pip install craftground
```

### Quick start (Ubuntu based systems)
Refer to the provided [Dockerfile](./Dockerfile) for a complete setup.

```bash
sudo apt-get update
sudo apt-get install -y openjdk-21-jdk python3-pip git \
    libgl1-mesa-dev libegl1-mesa-dev libglew-dev \ 
    libglu1-mesa-dev xorg-dev libglfw3-dev xvfb
apt-get clean
pip3 install --upgrade pip
pip3 install cmake # You need latest cmake, not the one provided by apt-get
pip3 install craftground
```

### Zero-copy observations
`ScreenEncodingMode.ZEROCOPY_TORCH` and `ZEROCOPY_JAX` keep each frame on the GPU.
On Apple Silicon they work with any PyTorch 2.x that provides MPS, so you can keep
the PyTorch version your project already uses. PyTorch 2.9 and newer import the
frame through Metal DLPack. Older 2.x releases receive it through a Metal copy on
the GPU. `RAW` and `PNG` work with any PyTorch. On Linux, zero-copy uses CUDA and
needs a CUDA-enabled PyTorch. See
[Minecraft 26.3 support](docs/mc263_support.md) for the Vulkan settings.

### Windows Setup
#### Resolve Windows Path Length Limitation
Note: you may need to enable long file path due to windows limitation. You can enable it by editing registry as mentioned [here](https://docs.python.org/3/using/windows.html#removing-the-max-path-limitation)

> In the latest versions of Windows, this limitation can be expanded to approximately 32,000 characters. Your administrator will need to activate the “Enable Win32 long paths” group policy, or set LongPathsEnabled to 1 in the registry key HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\FileSystem.

The following command does the same as the above instruction:
```cmd
reg add "HKLM\SYSTEM\CurrentControlSet\Control\FileSystem" /v LongPathsEnabled /t REG_DWORD /d 1 /f
```

#### Resolve Conda Installation Issues
Using conda is recommended for Windows users. You can install conda from [here](https://docs.anaconda.com/miniconda/). Make sure to execute
```powershell
powershell -ExecutionPolicy Bypass
conda init powershell
```
if you are using PowerShell, in the anaconda powershell prompt.


### Setup Headless Environment (Linux)
Refer to [Headless Environment Setup](docs/installation/headless.md) for setting up a headless environment.

### Install development version
```bash
pip install git+https://github.com/yhs0602/CraftGround.git@dev
```

## Run your first experiment
### Example repositories
- Check [the example repository](https://github.com/yhs0602/minecraft-simulator-benchmark) for benchmarking experiments.

### Example code
```python
from craftground import craftground
from stable_baselines3 import A2C

# Initialize environment
env = craftground.make(port=8023, isWorldFlat=True, ...)

# Train model
model = A2C("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=10000)
model.save("a2c_craftground")
```

### Game audio observations

CraftGround 2.9.2 can capture game audio on Minecraft 1.21, 26.2, and 26.3. Capture is opt-in and requires OpenAL Soft loopback support. Each observation carries 50 ms of signed 16-bit stereo PCM at 44.1 kHz in `obs["full"].audio_waveform`.

```bash
python -m pip install 'craftground[mc263]==2.9.2'
CRAFTGROUND_AUDIO_LOOPBACK=1 python my_experiment.py
```

Use `craftground.make(mc_version="26.3")` in `my_experiment.py`. For Minecraft 1.21, install `craftground==2.9.2` and call `craftground.make()`. For 26.2, install the `mc262` extra and select `mc_version="26.2"`. [Reading PCM in Python](docs/observation_space/index.md#audiowaveform)

## Environment Specifications
For detailed specifications, refer to the following documents:

- [Initial Environment](docs/configuration/initial_environment.md)
- [Observation Space](docs/observation_space/index.md)
- [Action Space](docs/action_space.md)


## Technical Details
See [Technical Details](docs/blog/technical_report.md) for detailed technical information.


## License and Acknowledgements
This project is licensed under the LGPL v3.0 license. The project includes code from the following sources:

### Devaju fonts
- Source: [Dejavu Fonts](https://dejavu-fonts.github.io/License.html)

### Gamma Utils

This project includes code licensed under the GNU Lesser General Public License v3.0:
- Source: [Gamma Utils project](https://github.com/Sjouwer/gamma-utils)
<!-- - `com.kyhsgeekcode.minecraftenv.mixin.GammaMixin` originates from the  -->

### Fabric-Carpet
This project includes code from the Fabric Carpet project, licensed under the MIT License:
- Source: [Fabric-Carpet Project](https://github.com/gnembon/fabric-carpet)


## Development / Customization
For detailed development and customization instructions, see [Develop](docs/develop.md).

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=yhs0602/CraftGround&type=Date)](https://www.star-history.com/#yhs0602/CraftGround&Date)
