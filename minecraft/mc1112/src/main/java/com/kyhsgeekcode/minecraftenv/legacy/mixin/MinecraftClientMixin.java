package com.kyhsgeekcode.minecraftenv.legacy.mixin;

import com.kyhsgeekcode.minecraftenv.legacy.LegacyEnvironment;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.gui.screen.Screen;
import net.minecraft.client.render.ClientTickTracker;
import org.lwjgl.input.Keyboard;
import org.lwjgl.input.Mouse;
import org.objectweb.asm.Opcodes;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(MinecraftClient.class)
abstract class MinecraftClientMixin {
    @Inject(method = "initializeGame", at = @At("HEAD"))
    private void craftgroundConnect(CallbackInfo ci) {
        LegacyEnvironment.connect((MinecraftClient) (Object) this);
    }

    @Inject(method = "runGameLoop", at = @At("HEAD"), cancellable = true)
    private void craftgroundReadAction(CallbackInfo ci) {
        LegacyEnvironment environment = LegacyEnvironment.instance();
        if (environment != null && !environment.beginFrame()) {
            ci.cancel();
        }
    }

    @Redirect(method = "runGameLoop", at = @At(value = "FIELD",
        target = "Lnet/minecraft/client/render/ClientTickTracker;ticksThisFrame:I", opcode = Opcodes.GETFIELD))
    private int craftgroundClientTickCount(ClientTickTracker ticker) {
        if (LegacyEnvironment.isControlled()) {
            ticker.tickDelta = 1.0F;
            return 1;
        }
        return ticker.ticksThisFrame;
    }

    @Inject(method = "runGameLoop", at = @At(value = "INVOKE",
        target = "Lnet/minecraft/client/MinecraftClient;setGlErrorMessage(Ljava/lang/String;)V", ordinal = 0))
    private void craftgroundAdvanceServer(CallbackInfo ci) {
        // Runs after the client ticks and before rendering, even when the game render is skipped.
        LegacyEnvironment environment = LegacyEnvironment.instance();
        if (environment != null) {
            environment.afterClientTicks();
        }
    }

    @Inject(method = "runGameLoop", at = @At(value = "INVOKE",
        target = "Lnet/minecraft/client/render/GameRenderer;render(FJ)V"))
    private void craftgroundResizeFramebuffer(CallbackInfo ci) {
        LegacyEnvironment environment = LegacyEnvironment.instance();
        if (environment != null) {
            environment.beforeRender();
        }
    }

    @Inject(method = "runGameLoop", at = @At(value = "INVOKE",
        target = "Lnet/minecraft/client/gl/Framebuffer;unbind()V"))
    private void craftgroundCapture(CallbackInfo ci) {
        LegacyEnvironment environment = LegacyEnvironment.instance();
        if (environment != null) {
            environment.afterRender();
        }
    }

    @Redirect(method = "runGameLoop", at = @At(value = "INVOKE",
        target = "Lnet/minecraft/client/gui/screen/Screen;shouldPauseGame()Z"))
    private boolean craftgroundKeepTicking(Screen screen) {
        return !LegacyEnvironment.isControlled() && screen.shouldPauseGame();
    }

    @Redirect(method = "tickKeyboard", at = @At(value = "INVOKE", target = "Lorg/lwjgl/input/Keyboard;next()Z"))
    private boolean craftgroundKeyboard() {
        return Keyboard.next() && !LegacyEnvironment.isControlled();
    }

    @Redirect(method = "tickMouse", at = @At(value = "INVOKE", target = "Lorg/lwjgl/input/Mouse;next()Z"))
    private boolean craftgroundMouse() {
        return Mouse.next() && !LegacyEnvironment.isControlled();
    }

    @Inject(method = "stop", at = @At("HEAD"))
    private void craftgroundRelease(CallbackInfo ci) {
        LegacyEnvironment environment = LegacyEnvironment.instance();
        if (environment != null) {
            environment.close();
        }
    }
}
