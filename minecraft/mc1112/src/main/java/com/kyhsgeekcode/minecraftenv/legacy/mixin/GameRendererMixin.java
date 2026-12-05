package com.kyhsgeekcode.minecraftenv.legacy.mixin;

import com.kyhsgeekcode.minecraftenv.legacy.LegacyEnvironment;
import net.minecraft.client.render.GameRenderer;
import org.lwjgl.opengl.Display;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;

@Mixin(GameRenderer.class)
abstract class GameRendererMixin {
    @Redirect(method = "render", at = @At(value = "INVOKE", target = "Lorg/lwjgl/opengl/Display;isActive()Z"))
    private boolean craftgroundIgnorePhysicalMouse() {
        return !LegacyEnvironment.isControlled() && Display.isActive();
    }
}
