from enum import Enum
import io
import sys
from typing import TYPE_CHECKING, Optional, Tuple, Union

from ..csv_logger import CsvLogger

from ..environment.action_space import ActionSpaceVersion
from ..font import get_font
from ..proto.observation_space_pb2 import ObservationSpaceMessage
from ..screen_encoding_modes import ScreenEncodingMode
import numpy as np
from packaging.version import Version
from PIL import Image, ImageDraw

from .vulkan_cuda import (
    DIRECT_BUFFER_HANDLE,
    VulkanCudaBufferReceiver,
    VulkanCudaImportError,
)


# The runtime sends a tagged Mach port only if the Python launcher advertises RGBA support.
METAL_RGBA_ENV = "CRAFTGROUND_VULKAN_METAL_RGBA"
METAL_RGBA_HANDLE_PREFIX = b"VKRG\x01"


class ObservationTensorType(Enum):
    NONE = 0
    CUDA_DLPACK = 1
    APPLE_TENSOR = 2
    JAX_NP = 3
    VULKAN_CUDA_DLPACK = 4
    APPLE_RGBA_TENSOR = 5


if TYPE_CHECKING:
    import torch
    import jax.numpy as jnp

    TorchArrayType = torch.Tensor
    JaxArrayType = jnp.ndarray
else:
    try:
        import torch

        TorchArrayType = torch.Tensor
    except ImportError:
        TorchArrayType = None
    try:
        import jax
        import jax.numpy as jnp

        JaxArrayType = jnp.ndarray
    except ImportError:
        JaxArrayType = None
ImageOutputType = Union[np.ndarray, "TorchArrayType", "JaxArrayType"]


def imports_metal_dlpack(torch_version: str) -> bool:
    # PyTorch 2.9 added kDLMetal import (pytorch/pytorch#158888).
    return Version(torch_version).release[:2] >= (2, 9)


class ObservationConverter:
    def __init__(
        self,
        output_type: ScreenEncodingMode,
        image_width: int,
        image_height: int,
        logger: CsvLogger,
        is_binocular: bool = False,
        render_action: bool = False,
        render_mode: Optional[str] = None,
        render_alternating_eyes: bool = False,
    ) -> None:
        self.output_type = output_type
        self.internal_type = ObservationTensorType.NONE
        self.surface_receiver = None
        self.vulkan_receiver: Optional[VulkanCudaBufferReceiver] = None
        self._cuda_read_finished = None
        self._metal_read_finished = None
        self._metal_frame_capsule = None
        self._metal_row_pitch = 0
        self._shared_frame = None
        self.image_width = image_width
        self.image_height = image_height

        self.logger = logger
        self.last_observations = [None, None]
        self.last_images = [None, None]
        self.is_binocular = is_binocular
        self.render_alternating_eyes_counter = 0
        self.render_action = render_action
        self.render_mode = render_mode
        self.render_alternating_eyes = render_alternating_eyes
        if is_binocular and output_type in (
            ScreenEncodingMode.ZEROCOPY_TORCH, ScreenEncodingMode.ZEROCOPY_JAX
        ):
            raise ValueError("Zero-copy capture does not support binocular vision")
        if sys.platform == "darwin" and output_type in (
            ScreenEncodingMode.ZEROCOPY_TORCH,
            ScreenEncodingMode.ZEROCOPY_JAX,
        ):
            import torch

            if Version(torch.__version__).release < (2, 0):
                raise RuntimeError(
                    "macOS zero-copy capture requires PyTorch >= 2.0 with MPS "
                    f"(installed: {torch.__version__}). "
                    "Upgrade PyTorch or use RAW or PNG capture."
                )
        if output_type == ScreenEncodingMode.ZEROCOPY_TORCH:
            try:
                from ..craftground_native import initialize_from_mach_port  # type: ignore
                from ..craftground_native import mtl_tensor_from_cuda_mem_handle  # type: ignore
            except ImportError:
                raise ImportError(
                    "To use zerocopy encoding mode, please install the craftground[cuda] package on linux or windows."
                    " If this error happens in macOS, please report it to the developers."
                )
        if output_type == ScreenEncodingMode.ZEROCOPY_JAX:
            try:
                import jax  # type: ignore
            except ImportError:
                raise ImportError(
                    "To use JAX encoding mode, please install the craftground[jax] package."
                )

    def finish_shared_frame_read(self) -> None:
        if self._cuda_read_finished is not None:
            self._cuda_read_finished.synchronize()
        if self._metal_read_finished is not None:
            self._metal_read_finished.synchronize()

    def release_shared_frame(self) -> None:
        try:
            self.finish_shared_frame_read()
        finally:
            self._cuda_read_finished = None
            self._metal_read_finished = None
            self._metal_frame_capsule = None
            self.surface_receiver = None
            if self.vulkan_receiver is not None:
                self.vulkan_receiver.close()
                self.vulkan_receiver = None
            self._shared_frame = None
            if self.internal_type != ObservationTensorType.NONE:
                self.last_observations[0] = None
                self.internal_type = ObservationTensorType.NONE

    def convert(
        self, observation: ObservationSpaceMessage
    ) -> Tuple[Optional[ImageOutputType]]:
        if self.output_type == ScreenEncodingMode.PNG:
            obs_1, obs_2 = None, None
            img_1, img_2 = None, None
            obs_1, img_1 = self.convert_png_observation(observation.image)
            if self.is_binocular:
                obs_2, img_2 = self.convert_png_observation(observation.image_2)
            self.last_observations[0], self.last_observations[1] = obs_1, obs_2
            self.last_images[0], self.last_images[1] = img_1, img_2
            return (obs_1, obs_2)
        elif self.output_type == ScreenEncodingMode.RAW:
            obs_1, obs_2 = None, None
            img_1, img_2 = None, None
            obs_1 = self.convert_raw_observation(observation.image)
            if self.is_binocular:
                obs_2 = self.convert_raw_observation(observation.image_2)
            self.last_observations[0], self.last_observations[1] = obs_1, obs_2
            return (obs_1, obs_2)
        elif self.output_type in (
            ScreenEncodingMode.ZEROCOPY_TORCH, ScreenEncodingMode.ZEROCOPY_JAX
        ):
            if self.internal_type == ObservationTensorType.NONE:
                self.initialize_zerocopy(observation.ipc_handle)
            direct_vulkan = (
                self.internal_type == ObservationTensorType.VULKAN_CUDA_DLPACK
            )
            if direct_vulkan:
                # flip() materializes a snapshot of the shared Vulkan buffer.
                snapshot = self._shared_frame[:, :, :3].flip(0)
            elif self._metal_frame_capsule is not None:
                snapshot = self._copy_metal_frame()
            else:
                snapshot = self._shared_frame.clone()
                if self._metal_read_finished is not None:
                    # Only the clone reads IOSurface. The remaining work uses private storage.
                    self._metal_read_finished.record()

            if self._cuda_read_finished is not None:
                import torch

                # The next action or reset can overwrite this buffer in Minecraft.
                self._cuda_read_finished.record(
                    torch.cuda.current_stream(snapshot.device)
                )

            if direct_vulkan:
                rgb = snapshot
            elif self.internal_type == ObservationTensorType.APPLE_TENSOR:
                rgb = snapshot[:, :, :3].flip((0, 2))
            else:
                rgb = snapshot[:, :, :3].flip(0)
            if self.output_type == ScreenEncodingMode.ZEROCOPY_JAX:
                import jax.dlpack

                try:
                    rgb = jax.dlpack.from_dlpack(rgb.contiguous())
                except (TypeError, ValueError, BufferError):
                    if rgb.device.type != "mps":
                        raise
                    rgb = jax.dlpack.from_dlpack(rgb.cpu().contiguous())
            self.last_observations[0] = rgb
            return (rgb, None)
        else:
            raise ValueError(f"Unknown output type: {self.output_type}")

    # when self.render_mode is None: no render is computed
    # when self.render_mode is "human": render returns None, envrionment is already being rendered on the screen
    # when self.render_mode is "rgb_array": render returns the image to be rendered
    # when self.render_mode is "ansi": render returns the text to be rendered
    # when self.render_mode is "rgb_array_list": render returns a list of images to be rendered
    # when self.render_mode is "rgb_tensor": render returns a torch tensor to be rendered
    def render(self):
        # select last_image and last_frame
        if self.render_mode is None:
            return None
        if self.render_mode == "human":
            # do not render anything
            return None
        if self.render_mode == "ansi":
            raise ValueError("Rendering mode ansi not supported")
        if self.render_mode == "rgb_array_list":
            raise ValueError("Rendering mode rgb_array_list not supported")

        if self.render_alternating_eyes:
            last_image = self.last_images[self.render_alternating_eyes_counter]
            last_rgb_frame = self.last_observations[
                self.render_alternating_eyes_counter
            ]
            self.render_alternating_eyes_counter = (
                1 - self.render_alternating_eyes_counter
            )
        else:
            last_image = self.last_images[0]
            last_rgb_frame = self.last_observations[0]
        if last_image is None and last_rgb_frame is None:
            return None

        if TorchArrayType is not None and isinstance(last_rgb_frame, TorchArrayType) and (
            self.render_mode != "rgb_array_tensor" or self.render_action
        ):
            last_rgb_frame = last_rgb_frame.cpu().numpy()
        if JaxArrayType is not None and isinstance(last_rgb_frame, JaxArrayType):
            last_rgb_frame = np.asarray(jax.device_get(last_rgb_frame))  # type: ignore

        # last_rgb_frame: np.ndarray or torch.Tensor
        # last_image: PIL.Image.Image or None
        if self.render_action and self.last_action:
            if last_image is None:
                # it is inevitable to convert the tensor to numpy array
                last_image = Image.fromarray(last_rgb_frame)
            with self.logger.profile("render_action"):
                draw = ImageDraw.Draw(last_image)
                if self.action_space_version == ActionSpaceVersion.V1_MINEDOJO:
                    text = self.action_to_symbol(self.last_action)
                elif self.action_space_version == ActionSpaceVersion.V2_MINERL_HUMAN:
                    text = self.action_v2_to_symbol(self.last_action)
                else:
                    raise ValueError(
                        f"Unknown action space version {self.action_space_version}"
                    )
                position = (0, 0)
                font = get_font()
                font_size = 8
                color = (255, 0, 0)
                draw.text(position, text, font=font, font_size=font_size, fill=color)
            return np.array(last_image)
        else:
            return last_rgb_frame

    def convert_png_observation(
        self, image_bytes: bytes
    ) -> Tuple[np.ndarray, Image.Image]:
        # decode png byte array to numpy array
        # Create a BytesIO object from the byte array
        with self.logger.profile("convert_observation/decode_png"):
            bytes_io = io.BytesIO(image_bytes)
            # Use PIL to open the image from the BytesIO object
            img = Image.open(bytes_io).convert("RGB")
            # Flip y axis
            img = img.transpose(Image.FLIP_TOP_BOTTOM)

        with self.logger.profile("convert_observation/convert_to_numpy"):
            # Convert the PIL image to a numpy array
            last_rgb_frame = np.array(img)
            arr = np.transpose(last_rgb_frame, (2, 1, 0))
            rgb_array_or_tensor = arr.astype(np.uint8)

        return rgb_array_or_tensor, img

    def convert_raw_observation(self, image_bytes: bytes) -> np.ndarray:
        # decode raw byte array to numpy array
        with self.logger.profile("convert_observation/decode_raw"):
            last_rgb_frame = np.frombuffer(image_bytes, dtype=np.uint8).reshape(
                (self.image_height, self.image_width, 3)
            )
            # Flip y axis using np
            last_rgb_frame = np.flip(last_rgb_frame, axis=0)
            rgb_array_or_tensor = last_rgb_frame
            # arr = np.transpose(last_rgb_frame, (2, 1, 0))  # channels, width, height
        return rgb_array_or_tensor

    def initialize_zerocopy(self, ipc_handle: bytes):
        import torch.utils.dlpack
        from ..craftground_native import initialize_from_mach_port  # type: ignore
        from ..craftground_native import mtl_tensor_from_cuda_mem_handle  # type: ignore

        if len(ipc_handle) == 0:
            raise ValueError("No ipc handle found.")
        if ipc_handle == DIRECT_BUFFER_HANDLE:
            receiver = self.vulkan_receiver
            if receiver is None:
                raise RuntimeError("Missing receiver for the Vulkan CUDA buffer")
            try:
                capsule = receiver.open(self.image_width, self.image_height)
                shared_frame = torch.utils.dlpack.from_dlpack(capsule)
            except Exception as error:
                raise VulkanCudaImportError(
                    f"Vulkan CUDA buffer import failed: {error}"
                ) from error
            self._shared_frame = shared_frame
            self.vulkan_receiver = None
            self._cuda_read_finished = torch.cuda.Event()
            self.internal_type = ObservationTensorType.VULKAN_CUDA_DLPACK
            return

        if self.vulkan_receiver is not None:
            self.vulkan_receiver.close()
            self.vulkan_receiver = None
        metal_rgba = len(ipc_handle) == len(METAL_RGBA_HANDLE_PREFIX) + 4 and (
            ipc_handle.startswith(METAL_RGBA_HANDLE_PREFIX)
        )
        if metal_rgba:
            ipc_handle = ipc_handle[len(METAL_RGBA_HANDLE_PREFIX) :]
        if len(ipc_handle) == 4:
            mach_port = int.from_bytes(ipc_handle, byteorder="little", signed=False)
            if (
                self.surface_receiver is not None
                and self.surface_receiver.name == mach_port
            ):
                capsule = self.surface_receiver.open(self.image_width, self.image_height)
            else:
                capsule = initialize_from_mach_port(
                    mach_port, self.image_width, self.image_height
                )
            if capsule is None:
                raise ValueError(f"Failed to initialize from mach port {mach_port}.")
            if imports_metal_dlpack(torch.__version__):
                self._shared_frame = torch.utils.dlpack.from_dlpack(capsule)
                self._metal_read_finished = torch.mps.Event(enable_timing=False)
            else:
                from ..craftground_native import metal_frame_row_pitch  # type: ignore

                self._metal_row_pitch = metal_frame_row_pitch(capsule)
                self._metal_frame_capsule = capsule
            self.internal_type = (
                ObservationTensorType.APPLE_RGBA_TENSOR
                if metal_rgba
                else ObservationTensorType.APPLE_TENSOR
            )
        else:
            cuda_dl_tensor = mtl_tensor_from_cuda_mem_handle(
                ipc_handle,
                self.image_width,
                self.image_height,
            )
            if not cuda_dl_tensor:
                raise ValueError("Invalid DLPack capsule: None")
            rgb_array_or_tensor = torch.utils.dlpack.from_dlpack(cuda_dl_tensor)
            print(rgb_array_or_tensor.shape)
            print(rgb_array_or_tensor.dtype)
            print(rgb_array_or_tensor.device)
            print(f"{rgb_array_or_tensor.data_ptr()=}\n\n")
            self._shared_frame = rgb_array_or_tensor
            self._cuda_read_finished = torch.cuda.Event()
            self.internal_type = ObservationTensorType.CUDA_DLPACK

    initialize_jax_zerocopy = initialize_zerocopy

    def _copy_metal_frame(self):
        """Copies the IOSurface into an MPS tensor for PyTorch < 2.9.

        These releases cannot import Metal DLPack, but their MPS storage
        pointer is the tensor's MTLBuffer, so Metal fills it without LibTorch.
        """
        import torch
        import torch.mps
        from ..craftground_native import copy_metal_frame_to_buffer  # type: ignore

        pitch = self._metal_row_pitch
        nbytes = pitch * self.image_height
        buffer = torch.empty(nbytes, dtype=torch.uint8, device="mps")
        # The MPS allocator may return memory that queued MPS work still uses.
        torch.mps.synchronize()
        copy_metal_frame_to_buffer(
            self._metal_frame_capsule, buffer.untyped_storage().data_ptr(), nbytes
        )
        return buffer.as_strided((self.image_height, self.image_width, 4), (pitch, 4, 1))
