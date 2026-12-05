package com.kyhsgeekcode.minecraftenv

import com.google.protobuf.ByteString
import com.kyhsgeekcode.minecraftenv.proto.ObservationSpace.AudioWaveform
import com.kyhsgeekcode.minecraftenv.proto.audioWaveform
import org.lwjgl.openal.ALC10
import org.lwjgl.openal.SOFTLoopback
import org.lwjgl.system.MemoryStack
import java.nio.ByteOrder

object AudioLoopbackCapturer {
    private val requested = System.getenv("CRAFTGROUND_AUDIO_LOOPBACK") == "1"
    private const val SAMPLE_RATE = 44100
    private const val CHANNELS = 2
    private const val SAMPLE_FRAMES = SAMPLE_RATE / 20 // 50 ms of game audio per observation
    private const val BUFFER_BYTES = SAMPLE_FRAMES * CHANNELS * Short.SIZE_BYTES

    private var device = 0L
    private var context = 0L

    // Minecraft uses this device and context for all its sources and manages their lifetime.
    fun openDevice(): Long {
        if (!requested) return 0
        if (!ALC10.alcIsExtensionPresent(0, "ALC_SOFT_loopback")) {
            printWithTime("OpenAL loopback is unavailable")
            return 0
        }

        val loopbackDevice = SOFTLoopback.alcLoopbackOpenDeviceSOFT(null as CharSequence?)
        if (loopbackDevice == 0L) {
            printWithTime("Could not open the OpenAL loopback device")
            return 0
        }

        val loopbackContext =
            MemoryStack.stackPush().use { stack ->
                val attributes =
                    stack.ints(
                        ALC10.ALC_FREQUENCY,
                        SAMPLE_RATE,
                        SOFTLoopback.ALC_FORMAT_CHANNELS_SOFT,
                        SOFTLoopback.ALC_STEREO_SOFT,
                        SOFTLoopback.ALC_FORMAT_TYPE_SOFT,
                        SOFTLoopback.ALC_SHORT_SOFT,
                        0,
                    )
                ALC10.alcCreateContext(loopbackDevice, attributes)
            }
        if (loopbackContext == 0L) {
            ALC10.alcCloseDevice(loopbackDevice)
            printWithTime("Could not create a 44.1 kHz stereo OpenAL loopback context")
            return 0
        }

        device = loopbackDevice
        context = loopbackContext
        return device
    }

    fun contextFor(devicePointer: Long): Long = if (devicePointer == device) context else 0L

    fun isActive(): Boolean = device != 0L

    fun detach(devicePointer: Long) {
        if (devicePointer == device) {
            device = 0L
            context = 0L
        }
    }

    fun capture(worldTick: Long): AudioWaveform? {
        if (!isActive()) return null

        return MemoryStack.stackPush().use { stack ->
            val samples = stack.malloc(BUFFER_BYTES)
            SOFTLoopback.alcRenderSamplesSOFT(device, samples, SAMPLE_FRAMES)
            val error = ALC10.alcGetError(device)
            if (error != ALC10.ALC_NO_ERROR) {
                printWithTime("OpenAL loopback render failed with error $error")
                return null
            }
            if (ByteOrder.nativeOrder() == ByteOrder.BIG_ENDIAN) {
                val source = samples.duplicate().order(ByteOrder.BIG_ENDIAN)
                samples.order(ByteOrder.LITTLE_ENDIAN)
                for (offset in 0 until BUFFER_BYTES step Short.SIZE_BYTES) {
                    samples.putShort(offset, source.getShort(offset))
                }
            }
            audioWaveform {
                pcmData = ByteString.copyFrom(samples)
                sampleRate = SAMPLE_RATE
                channels = CHANNELS
                bitsPerSample = Short.SIZE_BITS
                numSamples = SAMPLE_FRAMES
                timestampTicks = worldTick
            }
        }
    }
}
