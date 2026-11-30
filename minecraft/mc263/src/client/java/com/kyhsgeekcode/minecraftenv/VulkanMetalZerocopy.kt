package com.kyhsgeekcode.minecraftenv

import com.google.protobuf.ByteString
import com.kyhsgeekcode.minecraftenv.mixin.VulkanCommandEncoderAccessor
import com.mojang.renderpearl.api.GpuFormat
import com.mojang.renderpearl.backend.vulkan.VulkanDevice
import com.mojang.renderpearl.backend.vulkan.VulkanGpuTexture
import org.lwjgl.system.MemoryStack
import org.lwjgl.vulkan.EXTMetalObjects
import org.lwjgl.vulkan.VK10
import org.lwjgl.vulkan.VK12
import org.lwjgl.vulkan.VkImageBlit
import org.lwjgl.vulkan.VkImageCopy
import org.lwjgl.vulkan.VkImageCreateInfo
import org.lwjgl.vulkan.VkImportMetalIOSurfaceInfoEXT
import org.lwjgl.vulkan.VkMemoryAllocateInfo
import org.lwjgl.vulkan.VkMemoryRequirements
import org.lwjgl.vulkan.VkPhysicalDeviceMemoryProperties

/**
 * Imports the IOSurface shared with Python when creating the Vulkan image. A Python reader
 * that supports RGBA can consume an exact copy of the render target. Older readers use BGRA.
 * The frame fence in [Blaze3dCapture] completes before Python reads the surface.
 */
object VulkanMetalZerocopy {
    init {
        System.loadLibrary("native-lib")
    }

    var ipcHandle: ByteString = ByteString.EMPTY
        private set

    private val rgbaHandlePrefix = ByteString.copyFromUtf8("VKRG\u0001")
    private val supportsRgba = System.getenv("CRAFTGROUND_VULKAN_METAL_RGBA") == "1"
    private var rgba = false
    private var dstImage: Long = 0L
    private var dstMemory: Long = 0L
    private var ioSurfacePtr: Long = 0L

    /**
     * Call once per resolution, guarded like [FramebufferCapturer.initializeZeroCopy]. `device`
     * must be the live Vulkan device (see `MinecraftEnv.vulkanDeviceFromRenderSystem`).
     */
    fun initialize(
        device: VulkanDevice,
        sourceFormat: GpuFormat,
        width: Int,
        height: Int,
        pythonPid: Int,
    ) {
        if (ipcHandle != ByteString.EMPTY) return

        rgba = supportsRgba && sourceFormat == GpuFormat.RGBA8_UNORM
        ioSurfacePtr = createSharedIOSurfaceImpl(width, height, rgba)
        check(ioSurfacePtr != 0L) { "VulkanMetalZerocopy: failed to create IOSurface" }

        val vkDevice = device.vkDevice()
        val vkPhysicalDevice = vkDevice.physicalDevice

        MemoryStack.stackPush().use { stack ->
            val importInfo =
                VkImportMetalIOSurfaceInfoEXT.calloc(stack).apply {
                    sType(EXTMetalObjects.VK_STRUCTURE_TYPE_IMPORT_METAL_IO_SURFACE_INFO_EXT)
                    ioSurface(ioSurfacePtr)
                }
            val imageCreateInfo =
                VkImageCreateInfo
                    .calloc(stack)
                    .`sType$Default`()
                    .pNext(importInfo.address())
                    .imageType(VK10.VK_IMAGE_TYPE_2D)
                    .format(if (rgba) VK10.VK_FORMAT_R8G8B8A8_UNORM else VK10.VK_FORMAT_B8G8R8A8_UNORM)
                    .mipLevels(1)
                    .arrayLayers(1)
                    .samples(VK10.VK_SAMPLE_COUNT_1_BIT)
                    .tiling(VK10.VK_IMAGE_TILING_LINEAR)
                    .usage(VK10.VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                    .sharingMode(VK10.VK_SHARING_MODE_EXCLUSIVE)
                    .initialLayout(VK10.VK_IMAGE_LAYOUT_UNDEFINED)
            imageCreateInfo.extent().set(width, height, 1)

            val pImage = stack.mallocLong(1)
            VulkanUtilsCheck.check(
                VK10.vkCreateImage(vkDevice, imageCreateInfo, null, pImage),
                "vkCreateImage (Metal zerocopy destination)",
            )
            dstImage = pImage[0]

            val requirements = VkMemoryRequirements.calloc(stack)
            VK10.vkGetImageMemoryRequirements(vkDevice, dstImage, requirements)

            val memProperties = VkPhysicalDeviceMemoryProperties.calloc(stack)
            VK10.vkGetPhysicalDeviceMemoryProperties(vkPhysicalDevice, memProperties)
            val memoryTypeIndex = findMemoryTypeIndex(memProperties, requirements.memoryTypeBits())
            check(memoryTypeIndex >= 0) {
                "VulkanMetalZerocopy: no memory type matches requirements (bits=${requirements.memoryTypeBits()})"
            }

            val allocateInfo =
                VkMemoryAllocateInfo
                    .calloc(stack)
                    .`sType$Default`()
                    .allocationSize(requirements.size())
                    .memoryTypeIndex(memoryTypeIndex)

            val pMemory = stack.mallocLong(1)
            VulkanUtilsCheck.check(
                VK10.vkAllocateMemory(vkDevice, allocateInfo, null, pMemory),
                "vkAllocateMemory (Metal zerocopy IOSurface import)",
            )
            dstMemory = pMemory[0]

            VulkanUtilsCheck.check(
                VK10.vkBindImageMemory(vkDevice, dstImage, dstMemory, 0L),
                "vkBindImageMemory (Metal zerocopy destination)",
            )

            transitionToTransferDst(device, stack)
        }

        val machPortHandle = createMachPortForIOSurfaceImpl(ioSurfacePtr, pythonPid)
        check(machPortHandle != null && machPortHandle != ByteString.EMPTY) {
            "VulkanMetalZerocopy: failed to create mach port"
        }
        ipcHandle = if (rgba) rgbaHandlePrefix.concat(machPortHandle) else machPortHandle
    }

    // One-time UNDEFINED -> TRANSFER_DST_OPTIMAL transition, off the frame-critical path: a
    // transient command buffer submitted and waited on immediately, not the frame's own buffer.
    private fun transitionToTransferDst(
        device: VulkanDevice,
        stack: MemoryStack,
    ) {
        val transientCmd = device.createCommandEncoder().allocateAndBeginTransientCommandBuffer()

        val barrier =
            org.lwjgl.vulkan.VkImageMemoryBarrier
                .calloc(1, stack)
                .`sType$Default`()
                .srcAccessMask(0)
                .dstAccessMask(VK10.VK_ACCESS_TRANSFER_WRITE_BIT)
                .oldLayout(VK10.VK_IMAGE_LAYOUT_UNDEFINED)
                .newLayout(VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
                .srcQueueFamilyIndex(VK10.VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK10.VK_QUEUE_FAMILY_IGNORED)
                .image(dstImage)
        barrier[0].subresourceRange().apply {
            aspectMask(VK10.VK_IMAGE_ASPECT_COLOR_BIT)
            baseMipLevel(0)
            levelCount(1)
            baseArrayLayer(0)
            layerCount(1)
        }
        VK10.vkCmdPipelineBarrier(
            transientCmd,
            VK10.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK10.VK_PIPELINE_STAGE_TRANSFER_BIT,
            0,
            null,
            null,
            barrier,
        )

        device.graphicsQueue().beginSubmit().use { submission ->
            submission.executeCommands(transientCmd)
        }
        device.graphicsQueue().waitIdle()
    }

    private fun findMemoryTypeIndex(
        memProperties: VkPhysicalDeviceMemoryProperties,
        typeBits: Int,
    ): Int {
        for (i in 0 until memProperties.memoryTypeCount()) {
            if ((typeBits and (1 shl i)) != 0) {
                return i
            }
        }
        return -1
    }

    /**
     * Records this frame's copy into the same command buffer MC's frame is building.
     * Must be called from the same before-submit hook as [Blaze3dCapture.recordColorReadback],
     * before [Blaze3dCapture.armFence]. No CPU-side read follows - Python reads via the mach port
     * once the fence completes, same as it does for GL zerocopy.
     */
    fun recordCopy(
        device: VulkanDevice,
        colorTexture: VulkanGpuTexture,
        width: Int,
        height: Int,
    ) {
        val cmd = (device.createCommandEncoder() as VulkanCommandEncoderAccessor).invokeCommandBuffer()

        MemoryStack.stackPush().use { stack ->
            if (rgba) {
                check(colorTexture.format == GpuFormat.RGBA8_UNORM) {
                    "Vulkan Metal render target format changed after IOSurface initialization"
                }
                val region = VkImageCopy.calloc(1, stack)
                region[0].srcSubresource().set(VK10.VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1)
                region[0].dstSubresource().set(VK10.VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1)
                region.extent().set(width, height, 1)
                VK10.vkCmdCopyImage(
                    cmd,
                    colorTexture.vkImage(),
                    VK10.VK_IMAGE_LAYOUT_GENERAL,
                    dstImage,
                    VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    region,
                )
            } else {
                val region =
                    VkImageBlit
                        .calloc(1, stack)
                region[0].srcSubresource().set(VK10.VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1)
                region[0].dstSubresource().set(VK10.VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1)
                region.srcOffsets(1).set(width, height, 1)
                region.dstOffsets(1).set(width, height, 1)

                VK12.vkCmdBlitImage(
                    cmd,
                    colorTexture.vkImage(),
                    VK10.VK_IMAGE_LAYOUT_GENERAL,
                    dstImage,
                    VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    region,
                    VK10.VK_FILTER_NEAREST,
                )
            }
            // Full pipeline barrier, same coverage as VulkanCommandEncoder.memoryBarrier's private
            // instance overload - makes the write visible before this submission's fence signals,
            // which is what Blaze3dCapture.armFence()/awaitPendingFence() then waits on.
            com.mojang.renderpearl.backend.vulkan.VulkanCommandEncoder
                .memoryBarrier(cmd, stack)
        }
    }

    fun close() {
        if (dstImage == 0L && dstMemory == 0L && ioSurfacePtr == 0L) return
        // See MinecraftEnv.vulkanDeviceFromRenderSystem's kdoc: RenderSystem.getDevice() always
        // returns the GpuDevice wrapper, never VulkanDevice directly, so the actual backend must
        // be unwrapped via GpuDeviceBackendAccessor.
        val device =
            (
                com.mojang.blaze3d.systems.RenderSystem
                    .getDevice() as?
                    com.kyhsgeekcode.minecraftenv.mixin.GpuDeviceBackendAccessor
            )?.backend as? VulkanDevice
        // See VulkanCudaZerocopy.close()'s comment: recordCopy's submission may
        // still be in flight, so wait for it before destroying the image/memory it targets.
        device?.graphicsQueue()?.waitIdle()
        if (device != null) {
            if (dstImage != 0L) VK10.vkDestroyImage(device.vkDevice(), dstImage, null)
            if (dstMemory != 0L) VK10.vkFreeMemory(device.vkDevice(), dstMemory, null)
        }
        if (ioSurfacePtr != 0L) destroyIOSurfaceImpl(ioSurfacePtr)
        dstImage = 0L
        dstMemory = 0L
        ioSurfacePtr = 0L
        ipcHandle = ByteString.EMPTY
    }

    private external fun createSharedIOSurfaceImpl(
        width: Int,
        height: Int,
        rgba: Boolean,
    ): Long

    private external fun createMachPortForIOSurfaceImpl(
        ioSurfacePtr: Long,
        pythonPid: Int,
    ): ByteString?

    private external fun destroyIOSurfaceImpl(ioSurfacePtr: Long)
}

// vkCreateImage/vkAllocateMemory/vkBindImageMemory return VkResult ints; Blaze3D's own Vulkan
// backend has no public "throw if not VK_SUCCESS" helper, so this is the minimal local one.
private object VulkanUtilsCheck {
    fun check(
        result: Int,
        what: String,
    ) {
        check(result == VK10.VK_SUCCESS) { "VulkanMetalZerocopy: $what failed with VkResult $result" }
    }
}
