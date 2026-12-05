package com.kyhsgeekcode.minecraftenv.mixin;

import com.kyhsgeekcode.minecraftenv.AudioLoopbackCapturer;
import java.nio.IntBuffer;
import net.minecraft.client.sound.SoundEngine;
import org.lwjgl.openal.ALC10;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(SoundEngine.class)
public class SoundEngineMixin {
    @Shadow private long devicePointer;

    @Inject(method = "openDeviceOrFallback", at = @At("HEAD"), cancellable = true)
    private static void craftground$openLoopback(
            String deviceSpecifier, CallbackInfoReturnable<Long> cir) {
        long device = AudioLoopbackCapturer.INSTANCE.openDevice();
        if (device != 0L) {
            cir.setReturnValue(device);
        }
    }

    @Redirect(
            method = "init",
            at = @At(value = "INVOKE",
                    target = "Lorg/lwjgl/openal/ALC10;alcCreateContext(JLjava/nio/IntBuffer;)J",
                    remap = false))
    private long craftground$createContext(long device, IntBuffer attributes) {
        long context = AudioLoopbackCapturer.INSTANCE.contextFor(device);
        return context != 0L ? context : ALC10.alcCreateContext(device, attributes);
    }

    @Inject(method = "setDirectionalAudio", at = @At("HEAD"), cancellable = true)
    private void craftground$keepLoopbackFormat(boolean directionalAudio, CallbackInfo ci) {
        if (AudioLoopbackCapturer.INSTANCE.contextFor(devicePointer) != 0L) {
            // Vanilla resets the playback device without specifying the loopback format.
            ci.cancel();
        }
    }

    @Inject(method = "close", at = @At("HEAD"))
    private void craftground$detachLoopback(CallbackInfo ci) {
        AudioLoopbackCapturer.INSTANCE.detach(devicePointer);
    }
}
