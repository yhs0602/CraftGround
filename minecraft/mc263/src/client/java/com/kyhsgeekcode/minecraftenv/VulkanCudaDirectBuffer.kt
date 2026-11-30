package com.kyhsgeekcode.minecraftenv

import com.google.protobuf.ByteString
import com.kyhsgeekcode.minecraftenv.mixin.VulkanCommandEncoderAccessor
import com.mojang.renderpearl.backend.vulkan.VulkanCommandEncoder
import com.mojang.renderpearl.backend.vulkan.VulkanDevice
import com.mojang.renderpearl.backend.vulkan.VulkanGpuTexture
import org.lwjgl.system.MemoryStack
import org.lwjgl.vulkan.KHRExternalMemoryFd
import org.lwjgl.vulkan.VK10
import org.lwjgl.vulkan.VK11
import org.lwjgl.vulkan.VkBufferCreateInfo
import org.lwjgl.vulkan.VkBufferImageCopy
import org.lwjgl.vulkan.VkBufferMemoryBarrier
import org.lwjgl.vulkan.VkExportMemoryAllocateInfo
import org.lwjgl.vulkan.VkExternalBufferProperties
import org.lwjgl.vulkan.VkExternalMemoryBufferCreateInfo
import org.lwjgl.vulkan.VkMemoryAllocateInfo
import org.lwjgl.vulkan.VkMemoryDedicatedAllocateInfo
import org.lwjgl.vulkan.VkMemoryGetFdInfoKHR
import org.lwjgl.vulkan.VkMemoryRequirements
import org.lwjgl.vulkan.VkPhysicalDeviceExternalBufferInfo
import org.lwjgl.vulkan.VkPhysicalDeviceIDProperties
import org.lwjgl.vulkan.VkPhysicalDeviceMemoryProperties
import org.lwjgl.vulkan.VkPhysicalDeviceProperties2
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** A device-local linear buffer mapped directly into the Python process by CUDA. */
internal class VulkanCudaDirectBuffer(
    private val device: VulkanDevice,
) : AutoCloseable {
    private var buffer = 0L
    private var memory = 0L
    private var releasedToCuda = false

    val ipcHandle: ByteString = ByteString.copyFromUtf8("VKFD\u0001")

    fun initialize(
        width: Int,
        height: Int,
        socketPath: String,
    ): Boolean {
        val vkDevice = device.vkDevice()
        val physicalDevice = vkDevice.physicalDevice
        val handleType = VK11.VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
        val usage = VK10.VK_BUFFER_USAGE_TRANSFER_DST_BIT

        MemoryStack.stackPush().use { stack ->
            val query =
                VkPhysicalDeviceExternalBufferInfo
                    .calloc(stack)
                    .`sType$Default`()
                    .usage(usage)
                    .handleType(handleType)
            val properties = VkExternalBufferProperties.calloc(stack).`sType$Default`()
            VK11.vkGetPhysicalDeviceExternalBufferProperties(physicalDevice, query, properties)
            if (properties.externalMemoryProperties().externalMemoryFeatures() and
                VK11.VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT == 0
            ) {
                return false
            }

            val external =
                VkExternalMemoryBufferCreateInfo
                    .calloc(stack)
                    .`sType$Default`()
                    .handleTypes(handleType)
            val create =
                VkBufferCreateInfo
                    .calloc(stack)
                    .`sType$Default`()
                    .pNext(external.address())
                    .size(width.toLong() * height * 4)
                    .usage(usage)
                    .sharingMode(VK10.VK_SHARING_MODE_EXCLUSIVE)
            val result = stack.mallocLong(1)
            VulkanCudaUtilsCheck.check(VK10.vkCreateBuffer(vkDevice, create, null, result), "vkCreateBuffer")
            buffer = result[0]

            val requirements = VkMemoryRequirements.calloc(stack)
            VK10.vkGetBufferMemoryRequirements(vkDevice, buffer, requirements)
            val memoryProperties = VkPhysicalDeviceMemoryProperties.calloc(stack)
            VK10.vkGetPhysicalDeviceMemoryProperties(physicalDevice, memoryProperties)
            val memoryType =
                (0 until memoryProperties.memoryTypeCount()).firstOrNull { index ->
                    requirements.memoryTypeBits() and (1 shl index) != 0 &&
                        memoryProperties.memoryTypes(index).propertyFlags() and VK10.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT != 0
                } ?: return false

            val dedicated = VkMemoryDedicatedAllocateInfo.calloc(stack).`sType$Default`().buffer(buffer)
            val export =
                VkExportMemoryAllocateInfo
                    .calloc(stack)
                    .`sType$Default`()
                    .pNext(dedicated.address())
                    .handleTypes(handleType)
            val allocate =
                VkMemoryAllocateInfo
                    .calloc(stack)
                    .`sType$Default`()
                    .pNext(export.address())
                    .allocationSize(requirements.size())
                    .memoryTypeIndex(memoryType)
            VulkanCudaUtilsCheck.check(VK10.vkAllocateMemory(vkDevice, allocate, null, result), "vkAllocateMemory")
            memory = result[0]
            VulkanCudaUtilsCheck.check(VK10.vkBindBufferMemory(vkDevice, buffer, memory, 0), "vkBindBufferMemory")

            val id = VkPhysicalDeviceIDProperties.calloc(stack).`sType$Default`()
            val deviceProperties = VkPhysicalDeviceProperties2.calloc(stack).`sType$Default`().pNext(id.address())
            VK11.vkGetPhysicalDeviceProperties2(physicalDevice, deviceProperties)
            val metadata =
                ByteBuffer
                    .allocate(24)
                    .order(ByteOrder.LITTLE_ENDIAN)
                    .put(id.deviceUUID())
                    .putLong(requirements.size())
                    .array()

            val getFd =
                VkMemoryGetFdInfoKHR
                    .calloc(stack)
                    .`sType$Default`()
                    .memory(memory)
                    .handleType(handleType)
            val fd = stack.mallocInt(1)
            VulkanCudaUtilsCheck.check(KHRExternalMemoryFd.vkGetMemoryFdKHR(vkDevice, getFd, fd), "vkGetMemoryFdKHR")
            // JNI closes the local descriptor even if sending it fails.
            sendBufferFd(socketPath, fd[0], metadata)
        }
        return true
    }

    fun recordCopy(
        color: VulkanGpuTexture,
        width: Int,
        height: Int,
    ) {
        val cmd = (device.createCommandEncoder() as VulkanCommandEncoderAccessor).invokeCommandBuffer()
        MemoryStack.stackPush().use { stack ->
            val graphicsFamily = device.graphicsQueue().queueFamilyIndex()
            val externalFamily = VK11.VK_QUEUE_FAMILY_EXTERNAL
            val barrier = VkBufferMemoryBarrier.calloc(1, stack)
            barrier[0]
                .`sType$Default`()
                .buffer(buffer)
                .offset(0)
                .size(VK10.VK_WHOLE_SIZE)
            if (releasedToCuda) {
                // Python waits for the previous read before sending the next action.
                barrier[0]
                    .srcQueueFamilyIndex(externalFamily)
                    .dstQueueFamilyIndex(graphicsFamily)
                    .dstAccessMask(VK10.VK_ACCESS_TRANSFER_WRITE_BIT)
                VK10.vkCmdPipelineBarrier(
                    cmd,
                    VK10.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    VK10.VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0,
                    null,
                    barrier,
                    null,
                )
            }

            val region = VkBufferImageCopy.calloc(1, stack)
            region[0].imageSubresource().set(VK10.VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1)
            region[0].imageExtent().set(width, height, 1)
            VK10.vkCmdCopyImageToBuffer(cmd, color.vkImage(), VK10.VK_IMAGE_LAYOUT_GENERAL, buffer, region)

            barrier[0]
                .srcQueueFamilyIndex(graphicsFamily)
                .dstQueueFamilyIndex(externalFamily)
                .srcAccessMask(VK10.VK_ACCESS_TRANSFER_WRITE_BIT)
                .dstAccessMask(0)
            VK10.vkCmdPipelineBarrier(
                cmd,
                VK10.VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK10.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                0,
                null,
                barrier,
                null,
            )
            releasedToCuda = true
            VulkanCommandEncoder.memoryBarrier(cmd, stack)
        }
    }

    override fun close() {
        if (buffer == 0L) return
        if (releasedToCuda) device.graphicsQueue().waitIdle()
        VK10.vkDestroyBuffer(device.vkDevice(), buffer, null)
        if (memory != 0L) VK10.vkFreeMemory(device.vkDevice(), memory, null)
        buffer = 0L
        memory = 0L
        releasedToCuda = false
    }

    private external fun sendBufferFd(
        socketPath: String,
        fd: Int,
        metadata: ByteArray,
    )
}
