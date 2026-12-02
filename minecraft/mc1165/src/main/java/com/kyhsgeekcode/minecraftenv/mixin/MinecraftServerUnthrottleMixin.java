package com.kyhsgeekcode.minecraftenv.mixin;

import net.minecraft.server.MinecraftServer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.Constant;
import org.spongepowered.asm.mixin.injection.ModifyConstant;

// 1.16.5 has no /tick rate command (mc121 runs "/tick rate 10000"). The server loop sleeps until
// timeReference advances by 50ms per tick; shrinking that step to 1ms lets the server tick as fast as
// the client/server TickSynchronizer releases it.
@Mixin(MinecraftServer.class)
public class MinecraftServerUnthrottleMixin {
  @ModifyConstant(method = "runServer", constant = @Constant(longValue = 50L))
  private long unthrottleTick(long original) {
    return 1L;
  }
}
