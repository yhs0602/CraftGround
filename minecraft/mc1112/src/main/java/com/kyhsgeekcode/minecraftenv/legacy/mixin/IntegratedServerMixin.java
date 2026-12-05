package com.kyhsgeekcode.minecraftenv.legacy.mixin;

import com.kyhsgeekcode.minecraftenv.legacy.LegacyEnvironment;
import net.minecraft.server.integrated.IntegratedServer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(IntegratedServer.class)
abstract class IntegratedServerMixin {
    @Unique
    private LegacyEnvironment craftgroundTickOwner;

    @Inject(method = "setupWorld()V", at = @At("HEAD"))
    private void craftgroundWaitForClient(CallbackInfo ci) {
        LegacyEnvironment environment = LegacyEnvironment.instance();
        if (environment != null && environment.beginServerTick((IntegratedServer) (Object) this)) {
            craftgroundTickOwner = environment;
        }
    }

    @Inject(method = "setupWorld()V", at = @At("RETURN"))
    private void craftgroundFinishTick(CallbackInfo ci) {
        if (craftgroundTickOwner != null) {
            craftgroundTickOwner.endServerTick((IntegratedServer) (Object) this);
            craftgroundTickOwner = null;
        }
    }
}
