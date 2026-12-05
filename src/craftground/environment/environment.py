import os
import re
import shutil
import signal
import subprocess
from enum import Enum
import sys
import tempfile
import threading
from typing import Tuple, Optional, TypedDict, Union, List, Any, Dict
import weakref

import gymnasium as gym
import numpy as np
import psutil
from gymnasium.core import ActType, RenderFrame

from ..proto.observation_space_pb2 import ObservationSpaceMessage
from ..screen_encoding_modes import ScreenEncodingMode

from .action_space import (
    ActionSpaceVersion,
    action_v2_dict_to_message,
    declare_action_space,
    translate_action_to_v2,
)
from .observation_converter import METAL_RGBA_ENV, ObservationConverter
from .observation_space import declare_observation_space
from .runtime_packages import resolve_runtime_env_path
from .socket_ipc import SocketIPC
from .vulkan_cuda import (
    FD_SOCKET_ENV,
    VulkanCudaBufferReceiver,
    VulkanCudaImportError,
)

from ..csv_logger import CsvLogger, LogBackend
from ..initial_environment_config import InitialEnvironmentConfig
import torch


class ObservationTensorType(Enum):
    NONE = 0
    CUDA_DLPACK = 1
    APPLE_TENSOR = 2


class TypedObservation(TypedDict):
    full: ObservationSpaceMessage
    pov: Union[np.ndarray, torch.Tensor]
    rgb: Union[np.ndarray, torch.Tensor]
    pov_2: Union[np.ndarray, torch.Tensor]
    rgb_2: Union[np.ndarray, torch.Tensor]


def _descendants(pid: int) -> List[psutil.Process]:
    try:
        return psutil.Process(pid).children(recursive=True)
    except psutil.Error:
        return []


def _stop_processes(processes: List[psutil.Process], log, timeout: float = 10) -> None:
    alive = [proc for proc in processes if proc.is_running()]
    for proc in alive:
        try:
            proc.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(alive, timeout=timeout)
    for proc in alive:
        log(f"Killing runtime process {proc.pid} after SIGTERM")
        try:
            proc.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(alive, timeout=5)


class CraftGroundEnvironment(gym.Env):
    def __init__(
        self,
        initial_env: InitialEnvironmentConfig,
        action_space_version: ActionSpaceVersion = ActionSpaceVersion.V1_MINEDOJO,
        verbose=False,
        env_path=None,
        mc_version: str = "1.21",
        port=8000,
        find_free_port: bool = True,
        use_shared_memory: bool = False,
        render_action: bool = False,
        render_alternating_eyes: bool = False,
        use_terminate: bool = False,
        cleanup_world: bool = True,  # removes the world when the environment is closed
        use_vglrun: bool = False,  # use vglrun to run the server (headless 3d acceleration)
        no_threaded_optimizations: bool = True,
        track_native_memory: bool = False,
        ld_preload: Optional[str] = None,
        native_debug: bool = False,
        verbose_python: bool = False,
        verbose_gradle: bool = False,
        verbose_jvm: bool = False,
        profile: bool = False,
        profile_jni: bool = False,
    ):
        if use_shared_memory and sys.platform == "win32":
            raise ValueError("Windows requires socket transport (use_shared_memory=False)")
        if mc_version == "1.11.2":
            if use_shared_memory or initial_env.screen_encoding_mode != ScreenEncodingMode.RAW:
                raise ValueError("Minecraft 1.11.2 requires socket transport and RAW RGB")
            if initial_env.requires_depth or initial_env.eye_distance or initial_env.lidar_config:
                raise ValueError("Minecraft 1.11.2 supports a single RGB camera")
        self.action_space_version = action_space_version
        self.action_space = declare_action_space(action_space_version)
        self.observation_space = declare_observation_space(
            initial_env.imageSizeX, initial_env.imageSizeY
        )
        self.initial_env = initial_env
        self.initial_env_message = initial_env.to_initial_environment_message()

        self.use_terminate = use_terminate
        self.mc_version = mc_version
        self.cleanup_world = cleanup_world
        self.use_vglrun = use_vglrun
        self.no_threaded_optimizations = no_threaded_optimizations
        self.native_debug = native_debug
        self.track_native_memory = track_native_memory
        self.ld_preload = ld_preload
        self.encoding_mode = initial_env.screen_encoding_mode

        self.last_action = None
        self.render_action = render_action

        self.verbose = verbose
        self.verbose_python = verbose_python
        self.verbose_gradle = verbose_gradle
        self.verbose_jvm = verbose_jvm
        self.profile = profile
        self.profile_jni = profile_jni

        self.render_alternating_eyes = render_alternating_eyes
        self.render_alternating_eyes_counter = 0
        self.find_free_port = find_free_port
        self.queued_commands = []

        self.process = None
        self._legacy_run_dir = None
        self._runtime_processes: List[psutil.Process] = []
        self._vulkan_cuda_direct_disabled = False
        self.use_shared_memory = use_shared_memory
        if env_path is None:
            self.env_path = resolve_runtime_env_path(mc_version)
        else:
            self.env_path = env_path
            gradle_path = shutil.which("gradlew", path=self.env_path)
            if gradle_path is None:
                raise FileNotFoundError(
                    f"eXecutable gradlew not found in {self.env_path}. Please provide the correct path to the environment."
                )

        self.logger = CsvLogger(
            "py_log.csv",
            profile=profile,
            backend=LogBackend.BOTH if verbose_python else LogBackend.NONE,
        )

        self.observation_converter = ObservationConverter(
            self.initial_env.screen_encoding_mode,
            self.initial_env.imageSizeX,
            self.initial_env.imageSizeY,
            self.logger,
            self.initial_env.eye_distance > 0,
            self.render_action,
            self.render_mode,
        )

        if self.use_shared_memory:
            from .boost_ipc import BoostIPC  # type: ignore

            self.ipc = BoostIPC(
                port,
                find_free_port,
                self.initial_env_message,
                self.logger,
            )
        else:
            self.ipc = SocketIPC(
                self.logger,
                self.initial_env_message,
                port,
                find_free_port,
                listen_tcp=self.mc_version == "1.11.2",
            )

        weakref.finalize(self, self.close)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[TypedObservation, TypedObservation]:
        if options is None:
            options = {}
        fast_reset = options.get("fast_reset", True)
        extra_commands = options.get("extra_commands", [])

        self.ensure_alive(fast_reset, extra_commands, seed)

        try:
            final_obs = self._read_observation()
        except VulkanCudaImportError as error:
            self._vulkan_cuda_direct_disabled = True
            self.logger.log(f"{error}; restarting Minecraft with CUDA IPC")
            self.ensure_alive(False, extra_commands, seed)
            final_obs = self._read_observation()
        return final_obs, final_obs

    def _read_observation(self):
        with self.logger.profile("read_response"):
            res = self.ipc.read_observation()
        return self.convert_observation_v2(res)

    def convert_observation_v2(
        self, res: ObservationSpaceMessage
    ) -> Dict[str, Union[np.ndarray, "torch.Tensor", ObservationSpaceMessage]]:
        with self.logger.profile("convert_observation"):
            rgb_1, rgb_2 = self.observation_converter.convert(res)

        self.queued_commands = []
        res.yaw = ((res.yaw + 180) % 360) - 180
        final_obs: Dict[
            str, Union[np.ndarray, "torch.Tensor", ObservationSpaceMessage]
        ] = {
            "full": res,
            "pov": rgb_1,
            "rgb": rgb_1,
        }
        if rgb_2 is not None:
            final_obs["pov_2"] = rgb_2
            final_obs["rgb_2"] = rgb_2
        return final_obs

    @property
    def is_alive(self) -> bool:
        if self.process is None:
            return False
        exit_code = self.process.poll()
        if exit_code is not None:
            self.logger.log(f"Java process exited with code {exit_code}")
            return False
        return True

    # (alive and fast_reset) -> send fast reset
    # (alive and not fast_reset) -> destroy and start server
    # (not alive) -> start server
    def ensure_alive(self, fast_reset, extra_commands, seed: int):
        if self.is_alive:
            if fast_reset and self.mc_version != "1.11.2":
                self.observation_converter.finish_shared_frame_read()
                self.ipc.send_fastreset2(extra_commands)
                return
            else:
                self.terminate()
        else:
            if self.mc_version == "1.11.2" and self.process is not None:
                self.terminate(graceful=False)
            # The exporter may have exited between steps.
            self.observation_converter.release_shared_frame()

        if self.use_shared_memory:
            if self.ipc.closed or self.process is not None:
                from .boost_ipc import BoostIPC

                self.ipc.destroy()
                self.ipc = BoostIPC(
                    self.ipc.port, self.ipc.find_free_port, self.initial_env_message, self.logger
                )
        else:
            initial_environment = self.initial_env_message
            if self.mc_version == "1.11.2":
                initial_environment = type(self.initial_env_message)()
                initial_environment.CopyFrom(self.initial_env_message)
                if seed is not None:
                    initial_environment.seed = str(seed)
                initial_environment.initialExtraCommands.extend(extra_commands)
            self.ipc = SocketIPC(
                self.logger,
                initial_environment,
                self.ipc.port,
                self.ipc.find_free_port,
                listen_tcp=self.mc_version == "1.11.2",
            )

        self.start_server(seed=seed)

    def start_server(self, seed: int):
        # Minecraft can outlive its Gradle client; stop it before starting another.
        _stop_processes(self._runtime_processes, self.logger.log)
        self._runtime_processes = []
        # Remove orphan java processes
        self.ipc.remove_orphan_java_processes()
        # Prepare command
        my_env = os.environ.copy()
        if (
            sys.platform == "darwin"
            and self.mc_version in ("1.16.5", "1.21", "26.3")
            and self.encoding_mode in (
                ScreenEncodingMode.ZEROCOPY_TORCH,
                ScreenEncodingMode.ZEROCOPY_JAX,
            )
        ):
            from ..craftground_native import IOSurfaceReceiver

            receiver = IOSurfaceReceiver()
            self.observation_converter.surface_receiver = receiver
            my_env["CRAFTGROUND_IOSURFACE_RECEIVER"] = str(receiver.name)
            if self.mc_version == "26.3":
                my_env.setdefault(METAL_RGBA_ENV, "1")
        my_env["CRAFTGROUND_CLEANUP_WORLD"] = str(int(self.cleanup_world))
        my_env["USE_SHARED_MEMORY"] = str(int(self.use_shared_memory))
        my_env["VERBOSE"] = str(int(self.verbose_jvm))
        if self.track_native_memory:
            my_env["CRAFTGROUND_JVM_NATIVE_TRACKING"] = "detail"
        if self.native_debug:
            my_env["CRAFGROUND_NATIVE_DEBUG"] = "True"
        # configure permission of the gradlew
        gradlew_path = os.path.join(self.env_path, "gradlew")
        if not os.access(gradlew_path, os.X_OK):
            os.chmod(gradlew_path, 0o755)
        # update image settings of options.txt if exists
        options_txt_path = self.get_env_option_path()
        if options_txt_path is not None:
            if os.path.exists(options_txt_path):
                pass
                # self.update_override_resolutions(options_txt_path)

        if os.name == "nt":
            cmd = f".\\gradlew runClient -w --no-daemon"
        else:
            cmd = f"./gradlew runClient -w --no-daemon"  #  --args="--width {self.initial_env.imageSizeX} --height {self.initial_env.imageSizeY}"'
        if self.use_vglrun:
            cmd = f"vglrun {cmd}"
            if self.no_threaded_optimizations:  # __GL_THREADED_OPTIMIZATIONS=0
                cmd = f"__GL_THREADED_OPTIMIZATIONS=0 {cmd}"
        if self.ld_preload:
            my_env["LD_PRELOAD"] = self.ld_preload
        if self.profile_jni:
            my_env["CRAFTGROUND_NATIVE_PROFILE"] = "1"
        self.logger.log(f"Starting server with command: {cmd}")

        # Launch the server
        kwargs = dict(
            cwd=self.env_path,
            shell=True,
            stdout=subprocess.DEVNULL if not self.verbose_gradle else None,
            env=my_env,
        )

        if hasattr(os, "setsid"):
            # Linux / Unix
            kwargs["start_new_session"] = True
        elif sys.platform == "win32":
            # Windows
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

        try:
            if self.mc_version == "1.11.2":
                my_env["CRAFTGROUND_MC1112_TOKEN"] = self.ipc.prepare_connection()
                self._legacy_run_dir = tempfile.mkdtemp(
                    prefix="craftground-mc1112-",
                    dir=os.path.abspath(self.env_path) if os.name == "nt" else None,
                )
                my_env["CRAFTGROUND_MC1112_RUN_DIR"] = self._legacy_run_dir
                self.logger.log(f"Minecraft 1.11.2 run directory: {self._legacy_run_dir}")
            my_env["PORT"] = str(self.ipc.port)
            my_env.pop(FD_SOCKET_ENV, None)
            if self._vulkan_cuda_direct_disabled:
                my_env["CRAFTGROUND_VULKAN_CUDA_DIRECT"] = "0"
            if (
                sys.platform == "linux"
                and self.mc_version == "26.3"
                and my_env.get("CRAFTGROUND_VULKAN_CUDA_DIRECT") != "0"
                and self.encoding_mode in (
                    ScreenEncodingMode.ZEROCOPY_TORCH,
                    ScreenEncodingMode.ZEROCOPY_JAX,
                )
            ):
                from .. import craftground_native

                if hasattr(craftground_native, "cuda_tensor_from_vulkan_buffer"):
                    receiver = VulkanCudaBufferReceiver()
                    self.observation_converter.vulkan_receiver = receiver
                    my_env[FD_SOCKET_ENV] = receiver.path
            self.process = subprocess.Popen(cmd, **kwargs)
            self.server_event = threading.Event()
            threading.Thread(
                target=self.monitor_process,
                args=(self.process, self.server_event, self.ipc),
                daemon=True,
            ).start()

            self.ipc.start_communication(self.server_event)
            # Gradle runs Minecraft under a daemon in another process group.
            self._runtime_processes = _descendants(self.process.pid)
        except BaseException:
            # No action is valid until the runtime acknowledges the handshake.
            try:
                self.terminate(graceful=False)
            except Exception as error:
                self.logger.log(f"Failed to clean up after startup: {error}")
            raise

    def monitor_process(self, process, server_event, ipc):
        process.wait()
        self.logger.log(f"Java process exited with code {process.returncode}")
        server_event.set()
        if self.use_shared_memory:
            ipc.notify_process_exit()

    def update_override_resolutions(self, options_txt_path):
        with open(options_txt_path, "r") as file:
            text = file.read()

            # Define the patterns for overrideWidth and overrideHeight
        width_pattern = r"overrideWidth:\d+"
        height_pattern = r"overrideHeight:\d+"

        # Update or add overrideWidth
        if re.search(width_pattern, text):
            text = re.sub(
                width_pattern, f"overrideWidth:{self.initial_env.imageSizeX}", text
            )
        else:
            text += f"\noverrideWidth:{self.initial_env.imageSizeX}"

        # Update or add overrideHeight
        if re.search(height_pattern, text):
            text = re.sub(
                height_pattern, f"overrideHeight:{self.initial_env.imageSizeY}", text
            )
        else:
            text += f"\noverrideHeight:{self.initial_env.imageSizeY}"

        # Write the updated text back to the file
        with open(options_txt_path, "w") as file:
            file.write(text)
        print(
            f"Updated {options_txt_path} to {self.initial_env.imageSizeX}x{self.initial_env.imageSizeY}"
        )

    def step(self, action: ActType) -> Tuple[
        TypedObservation,
        float,
        bool,
        bool,
        TypedObservation,
    ]:
        # send the action
        self.last_action = action
        with self.logger.profile("send_action_and_commands"):
            self.observation_converter.finish_shared_frame_read()
            # Translate the action v1 to v2
            if self.action_space_version == ActionSpaceVersion.V1_MINEDOJO:
                translated_action = translate_action_to_v2(action)
            else:
                translated_action = action

            self.ipc.send_action(
                action_v2_dict_to_message(translated_action), self.queued_commands
            )
        self.queued_commands.clear()
        # read the response
        self.logger.log("Sent action and reading response...")
        final_obs = self._read_observation()

        reward = 0  # Initialize reward to zero
        done = False  # Initialize done flag to False
        truncated = False  # Initialize truncated flag to False
        return (
            final_obs,
            reward,
            done,
            truncated,
            final_obs,
        )

    # when self.render_mode is None: no render is computed
    # when self.render_mode is "human": render returns None, envrionment is already being rendered on the screen
    # when self.render_mode is "rgb_array": render returns the image to be rendered
    # when self.render_mode is "ansi": render returns the text to be rendered
    # when self.render_mode is "rgb_array_list": render returns a list of images to be rendered
    # when self.render_mode is "rgb_tensor": render returns a torch tensor to be rendered
    def render(self) -> Union[RenderFrame, List[RenderFrame], None]:
        return self.observation_converter.render()

    @property
    def render_mode(self) -> Optional[str]:
        return "rgb_array"

    def close(self):
        if not self.use_terminate:
            self.terminate()
        else:
            print("Not terminating the java process")

    def add_command(self, command: str):
        self.queued_commands.append(command)

    def add_commands(self, commands: List[str]):
        self.queued_commands.extend(commands)

    def terminate(self, *, graceful=True):
        try:
            self.observation_converter.release_shared_frame()
        except Exception as error:
            self.logger.log(f"Failed to release the shared GPU frame: {error}")
        self.server_event = None
        try:
            wait_for_exit = (
                graceful and self.mc_version in ("1.11.2", "26.3") and self.ipc.is_alive()
            )
            if self.use_shared_memory and wait_for_exit and self.is_alive:
                self.ipc.send_commands(["exit"])
            elif not self.use_shared_memory:
                self.ipc.destroy(send_exit=graceful)
        except Exception:
            wait_for_exit = False

        p = self.process
        runtime_processes = {proc.pid: proc for proc in self._runtime_processes}
        self._runtime_processes = []
        if p and p.poll() is None:
            for proc in _descendants(p.pid):
                runtime_processes.setdefault(proc.pid, proc)
        if not p:
            if self.use_shared_memory:
                self.ipc.destroy()
            self.logger.log("No process to terminate")
            self._cleanup_legacy_run()
            return

        pid = p.pid
        try:
            if p.poll() is not None:
                return
            # The 26.3 exit handler stops the integrated server and finalizes the save.
            if wait_for_exit:
                try:
                    p.wait(timeout=10)
                    return
                except subprocess.TimeoutExpired:
                    pass
            if hasattr(os, "getpgid"):
                # Unix: Process group kill
                try:
                    pgrp = os.getpgid(pid)
                    os.killpg(pgrp, signal.SIGTERM)
                    self.logger.log(f"Sent SIGTERM to process group {pgrp}(pid {pid})")
                except Exception as e:
                    self.logger.log(f"SIGTERM failed: {e}")

                try:
                    p.wait(timeout=10)
                except Exception:
                    self.logger.log("Wait timeout; sending SIGKILL")
                    try:
                        os.killpg(pgrp, signal.SIGKILL)
                    except Exception as e:
                        self.logger.log(f"SIGKILL failed: {e}")
            else:
                # Windows
                try:
                    # Popen with CREATE_NEW_PROCESS_GROUP uses CTRL_BREAK_EVENT
                    p.send_signal(signal.CTRL_BREAK_EVENT)
                    self.logger.log(f"Sent CTRL_BREAK_EVENT to pid {pid}")
                except Exception as e:
                    self.logger.log(
                        f"CTRL_BREAK_EVENT failed: {e}; calling terminate()"
                    )
                    try:
                        p.terminate()
                    except Exception as e2:
                        self.logger.log(f"terminate() failed: {e2}")

                try:
                    p.wait(timeout=10)
                except Exception:
                    self.logger.log("Wait timeout; calling kill()")
                    try:
                        p.kill()
                    except Exception as e:
                        self.logger.log(f"kill() failed: {e}")
        except Exception as e:
            self.logger.log(f"Terminate error: {e}")
            try:
                if sys.platform == "win32":
                    p.kill()
                else:
                    os.kill(pid, signal.SIGKILL)
            except Exception:
                pass
        finally:
            self.process = None
            if self.use_shared_memory:
                self.ipc.destroy()
            # Killing the Gradle client's group leaves its daemon and Minecraft running.
            _stop_processes(list(runtime_processes.values()), self.logger.log)
            self._cleanup_legacy_run()
            self.logger.log("Terminated the java process")

    def _cleanup_legacy_run(self):
        if self._legacy_run_dir and self.cleanup_world:
            shutil.rmtree(self._legacy_run_dir, ignore_errors=True)
        self._legacy_run_dir = None

    @staticmethod
    def get_env_base_path() -> str:
        current_file = os.path.abspath(__file__)
        current_dir = os.path.dirname(current_file)
        package_dir = os.path.dirname(current_dir)
        env_dir = os.path.join(package_dir, "minecraft", "mc121", "run")
        return env_dir

    @staticmethod
    def get_env_save_path() -> str:
        return os.path.join(CraftGroundEnvironment.get_env_base_path(), "saves")

    @staticmethod
    def get_env_option_path() -> str:
        return os.path.join(CraftGroundEnvironment.get_env_base_path(), "options.txt")

    def __del__(self):
        if hasattr(self, "observation_converter") and hasattr(self, "ipc"):
            self.close()
        if getattr(self, "logger", None):
            self.logger.close()
