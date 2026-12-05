package com.kyhsgeekcode.minecraftenv.legacy.mixin;

import com.kyhsgeekcode.minecraftenv.legacy.LegacyEnvironment;
import net.minecraft.server.MinecraftServer;
import org.objectweb.asm.Opcodes;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.ModifyVariable;
import org.spongepowered.asm.mixin.injection.Redirect;

@Mixin(MinecraftServer.class)
abstract class MinecraftServerUnthrottleMixin {
    @ModifyVariable(method = "run", at = @At(value = "STORE", ordinal = 0), index = 5)
    private long craftgroundIgnoreWallTime(long elapsedMillis) {
        // Time spent waiting for the next Python action must not accrue catch-up ticks.
        return LegacyEnvironment.isControlled() ? 0L : elapsedMillis;
    }

    @ModifyVariable(method = "run", at = @At(value = "FIELD",
        target = "Lnet/minecraft/server/MinecraftServer;timeReference:J",
        opcode = Opcodes.PUTFIELD, ordinal = 1, shift = At.Shift.AFTER), index = 1)
    private long craftgroundScheduleOneTick(long accumulatedMillis) {
        // Vanilla consumes 50 ms while the accumulator is strictly greater than 50.
        // One iteration enters the integrated server's existing per-action tick gate.
        return LegacyEnvironment.isControlled() ? 51L : accumulatedMillis;
    }

    @Redirect(method = "run", at = @At(value = "INVOKE", target = "Ljava/lang/Thread;sleep(J)V"))
    private void craftgroundSkipTickDelay(long millis) throws InterruptedException {
        if (!LegacyEnvironment.isControlled()) {
            Thread.sleep(millis);
        }
    }
}
