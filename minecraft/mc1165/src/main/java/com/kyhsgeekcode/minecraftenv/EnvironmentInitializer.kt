package com.kyhsgeekcode.minecraftenv

import com.kyhsgeekcode.minecraftenv.mixin.ChatVisibleMessageAccessor
import com.kyhsgeekcode.minecraftenv.mixin.WindowSizeAccessor
import com.kyhsgeekcode.minecraftenv.proto.InitialEnvironment
import com.kyhsgeekcode.minecraftenv.proto.InitialEnvironment.InitialEnvironmentMessage
import net.minecraft.client.MinecraftClient
import net.minecraft.client.gui.hud.ChatHud
import net.minecraft.client.gui.screen.TitleScreen
import net.minecraft.client.network.ClientPlayerEntity
import net.minecraft.client.option.NarratorMode
import net.minecraft.client.tutorial.TutorialStep
import net.minecraft.resource.DataPackSettings
import net.minecraft.resource.ResourcePackSource
import net.minecraft.server.MinecraftServer
import net.minecraft.sound.SoundCategory
import net.minecraft.util.FileNameUtil
import net.minecraft.util.WorldSavePath
import net.minecraft.util.registry.DynamicRegistryManager
import net.minecraft.world.Difficulty
import net.minecraft.world.GameMode
import net.minecraft.world.GameRules
import net.minecraft.world.gen.GeneratorOptions
import net.minecraft.world.level.LevelInfo
import org.lwjgl.glfw.GLFW
import java.nio.file.Files
import java.util.Properties
import kotlin.io.path.Path
import kotlin.io.path.copyTo

interface CommandExecutor {
    fun runCommand(
        server: ClientPlayerEntity,
        command: String,
    )
}

// Minecraft 1.16.5 port of the mc121 initializer.
// Differences from mc121:
//  - Worlds are created/opened through MinecraftClient.createWorld/startIntegratedServer instead of
//    clicking through the 1.21 tabbed CreateWorldScreen, so seed, world type, game mode, difficulty
//    and generate_structures from InitialEnvironmentMessage are applied directly.
//  - 1.16.5 has no /tick command; the server tick throttle is removed by MinecraftServerUnthrottleMixin.
//  - 1.16.5 has no simulation distance or accessibility onboarding options.
class EnvironmentInitializer(
    private val initialEnvironment: InitialEnvironmentMessage,
    private val csvLogger: CsvLogger,
) {
    private var hasRunInitWorld: Boolean = false
    var initWorldFinished: Boolean = false
        private set

    private lateinit var player: ClientPlayerEntity
    private var hasMinimizedWindow: Boolean = false

    private var initializedClient = false
    private var finishedEnteringWorld = false

    fun onClientTick(client: MinecraftClient) {
        if (finishedEnteringWorld && initializedClient) {
            return
        }
        csvLogger.profileStartPrint("Minecraft_env/onInitialize/ClientTick/EnvironmentInitializer/onClientTick")
        disableNarrator(client)
        if (!finishedEnteringWorld && client.currentScreen is TitleScreen) {
            if (!initialEnvironment.levelDisplayNameToPlay.isNullOrEmpty()) {
                enterExistingWorld(client, initialEnvironment.levelDisplayNameToPlay)
            } else {
                createNewWorldAndEnter(client)
            }
        }
        val window = client.window
        val windowSizeGetter = (window as WindowSizeAccessor)
        val glfwScaleWidth = FloatArray(1)
        val glfwScaleHeight = FloatArray(1)
        GLFW.glfwGetWindowContentScale(window.handle, glfwScaleWidth, glfwScaleHeight)
        val desiredWindowWidth = (initialEnvironment.imageSizeX / glfwScaleWidth[0]).toInt()
        val desiredWindowHeight = (initialEnvironment.imageSizeY / glfwScaleHeight[0]).toInt()
        if (windowSizeGetter.windowedWidth != desiredWindowWidth ||
            windowSizeGetter.windowedHeight != desiredWindowHeight
        ) {
            // 1.16.5's Window has no setWindowedSize; GLFW's size callback updates Window's fields.
            GLFW.glfwSetWindowSize(window.handle, desiredWindowWidth, desiredWindowHeight)
            client.onResolutionChanged()
        }
        if (!hasMinimizedWindow) {
            GLFW.glfwIconifyWindow(window.handle)
            hasMinimizedWindow = true
        }
        disablePauseOnLostFocus(client)
        setHudHidden(client, initialEnvironment.hudHidden)
        setRenderDistance(client, initialEnvironment.renderDistance)
        disableVSync(client)
        disableSound(client)
        disableTutorial(client)
        setMaxFPSToUnlimited(client)
        if (initialEnvironment.noFovEffect) {
            setFovEffectDisabled(client)
        }
        initializedClient = true
        csvLogger.profileEndPrint("Minecraft_env/onInitialize/ClientTick/EnvironmentInitializer/onClientTick")
    }

    private fun enterExistingWorld(
        client: MinecraftClient,
        levelDisplayName: String,
    ) {
        println("Entering existing world: $levelDisplayName")
        val summary =
            client.levelStorage.levelList.firstOrNull { it.displayName == levelDisplayName }
                ?: throw IllegalStateException("World with display name '$levelDisplayName' not found")
        finishedEnteringWorld = true
        client.startIntegratedServer(summary.name)
    }

    private fun createNewWorldAndEnter(client: MinecraftClient) {
        val registryManager = DynamicRegistryManager.create()
        val properties = Properties()
        if (initialEnvironment.seed.isNotEmpty()) {
            properties["level-seed"] = initialEnvironment.seed
        }
        properties["generate-structures"] = initialEnvironment.generateStructures.toString()
        properties["level-type"] =
            when (initialEnvironment.worldType) {
                InitialEnvironment.WorldType.SUPERFLAT -> {
                    "flat"
                }

                InitialEnvironment.WorldType.LARGE_BIOMES -> {
                    "largebiomes"
                }

                InitialEnvironment.WorldType.AMPLIFIED -> {
                    "amplified"
                }

                InitialEnvironment.WorldType.SINGLE_BIOME -> {
                    println("SINGLE_BIOME is not supported on Minecraft 1.16.5; using the default world type")
                    "default"
                }

                else -> {
                    "default"
                }
            }
        if (initialEnvironment.worldType == InitialEnvironment.WorldType.SUPERFLAT &&
            initialEnvironment.worldTypeArgs.isNotEmpty()
        ) {
            properties["generator-settings"] = initialEnvironment.worldTypeArgs
        }
        var generatorOptions = GeneratorOptions.fromProperties(registryManager, properties)
        if (initialEnvironment.bonusChest) {
            generatorOptions = generatorOptions.withBonusChest()
        }
        val hardcore = initialEnvironment.gamemode == InitialEnvironment.GameMode.HARDCORE
        val gameMode =
            when (initialEnvironment.gamemode) {
                InitialEnvironment.GameMode.CREATIVE -> GameMode.CREATIVE
                else -> GameMode.SURVIVAL
            }
        val difficulty =
            when (initialEnvironment.difficulty) {
                InitialEnvironment.Difficulty.PEACEFUL -> Difficulty.PEACEFUL
                InitialEnvironment.Difficulty.EASY -> Difficulty.EASY
                InitialEnvironment.Difficulty.HARD -> Difficulty.HARD
                else -> Difficulty.NORMAL
            }
        val levelName = "New World"
        val levelInfo =
            LevelInfo(
                levelName,
                gameMode,
                hardcore,
                if (hardcore) Difficulty.HARD else difficulty,
                true, // commands are required for initialization and fast reset
                GameRules(),
                DataPackSettings.SAFE_MODE,
            )
        val saveDirectoryName = FileNameUtil.getNextUniqueName(client.levelStorage.savesDirectory, levelName, "")
        println("Creating world '$saveDirectoryName' with $properties")
        finishedEnteringWorld = true
        client.createWorld(saveDirectoryName, levelInfo, registryManager, generatorOptions)
    }

    private fun disableSound(client: MinecraftClient) {
        val options = client.options ?: return
        if (options.getSoundVolume(SoundCategory.MASTER) != 0.0f) {
            options.setSoundVolume(SoundCategory.MASTER, 0.0f)
        }
    }

    private fun disableNarrator(client: MinecraftClient) {
        val options = client.options ?: return
        if (options.narrator != NarratorMode.OFF) {
            options.narrator = NarratorMode.OFF
            options.write()
            println("Disabled narrator")
        }
    }

    private fun disableTutorial(client: MinecraftClient) {
        client.tutorialManager?.setStep(TutorialStep.NONE)
    }

    private fun disableVSync(client: MinecraftClient) {
        val options = client.options ?: return
        if (options.enableVsync) {
            options.enableVsync = false
            client.window.setVsync(false)
            options.write()
            println("Disabled VSync")
        }
    }

    private fun setRenderDistance(
        client: MinecraftClient,
        renderDistance: Int,
    ) {
        val options = client.options ?: return
        if (options.viewDistance != renderDistance) {
            options.viewDistance = renderDistance
            options.write()
            println("Set render distance to $renderDistance")
        }
    }

    fun reset(
        chatHud: ChatHud,
        commandExecutor: CommandExecutor,
        variableCommandAfterReset: List<String>,
    ) {
        println("Resetting...")
        hasRunInitWorld = false
        initWorldFinished = false
        chatHud.clear(true)
        onWorldTick(null, chatHud, commandExecutor, variableCommandAfterReset)
    }

    fun onWorldTick(
        minecraftServer: MinecraftServer?,
        chatHud: ChatHud,
        commandExecutor: CommandExecutor,
        variableCommandsAfterReset: List<String>,
    ) {
        player = MinecraftClient.getInstance().player ?: return

        // Get the chat messages to check if the initialization is done, and clear the chat
        val messages = ArrayList((chatHud as ChatVisibleMessageAccessor).visibleMessages)
        val contents =
            messages.map {
                val builder = StringBuilder()
                it.text.accept { _, _, codePoint ->
                    builder.appendCodePoint(codePoint)
                    true
                }
                it.creationTick to builder.toString()
            }
        val hasInitFinishMessage = contents.any { it.second.contains("Initialization Done") }
        initWorldFinished = initWorldFinished || hasInitFinishMessage
        // 1.16.5 splits a chat message into one visible line per wrapped row; each row is
        // reported as its own chat message.
        contents.forEach { (addedTime, content) ->
            chatList.add(ChatMessageRecord(addedTime, content))
        }
        chatHud.clear(true)
        if (hasRunInitWorld) {
            return
        }
        // copy the path to world file
        minecraftServer?.getSavePath(WorldSavePath.GENERATED)?.let { path ->
            println("World path: $path")
            // path / minecraft / structures / name.nbt
            val structuresPath = path.resolve("minecraft").resolve("structures")
            if (!Files.exists(structuresPath)) {
                Files.createDirectories(structuresPath)
            }
            for (structure in initialEnvironment.structurePathsList) {
                val structureName = structure.substringAfterLast('/')
                val targetPath = structuresPath.resolve(structureName)
                val sourcePath = Path(structure)
                println("Copying structure file: $sourcePath to $targetPath")
                sourcePath.copyTo(targetPath, true)
            }
        } ?: run {
            println("World path not found; server: $minecraftServer")
        }

        minecraftServer?.getSavePath(WorldSavePath.RESOURCES_ZIP)?.let { targetZipPath ->
            val sourcePath = Path(initialEnvironment.resourceZipPath)
            if (initialEnvironment.resourceZipPath.isEmpty() || !Files.exists(sourcePath)) {
                println("Resource zip path not found: $sourcePath")
                return@let
            }
            println("Copying resource zip file: $sourcePath to $targetZipPath")
            sourcePath.copyTo(targetZipPath, true)
            println("Loading world resource pack")
            MinecraftClient
                .getInstance()
                .resourcePackProvider
                .loadServerPack(targetZipPath.toFile(), ResourcePackSource.PACK_SOURCE_WORLD)
        } ?: run {
            println("Resource zip path not found; server: $minecraftServer")
        }

        minecraftServer?.getSavePath(WorldSavePath.ROOT)?.let { rootPath ->
            val dataPath = rootPath.resolve("data")
            val mapSrcPath = Path(initialEnvironment.mapDirPath)
            if (initialEnvironment.mapDirPath.isEmpty() || !Files.exists(mapSrcPath)) {
                println("Map directory path not found: $mapSrcPath")
                return@let
            }
            println("Copying map directory: $mapSrcPath to $dataPath")
            mapSrcPath.toFile().listFiles()?.forEach { file ->
                if (!file.isDirectory) {
                    val targetPath = dataPath.resolve(file.name)
                    file.copyTo(targetPath.toFile(), true)
                    println("Copied file: ${file.name} to $targetPath")
                }
            }
        } ?: run {
            println("Root path not found; server: $minecraftServer")
        }

        // NOTE: should be called only once when initial environment is set
        for (command in initialEnvironment.initialExtraCommandsList) {
            commandExecutor.runCommand(this.player, "/$command")
        }
        for (command in variableCommandsAfterReset) {
            commandExecutor.runCommand(this.player, "/$command")
        }
        commandExecutor.runCommand(this.player, "/say Initialization Done")
        initWorldFinished = false
        hasRunInitWorld = true
    }

    private fun disablePauseOnLostFocus(client: MinecraftClient) {
        val options = client.options ?: return
        if (options.pauseOnLostFocus) {
            println("Disabled pause on lost focus")
            options.pauseOnLostFocus = false
            options.write()
        }
    }

    private fun setHudHidden(
        client: MinecraftClient,
        hudHidden: Boolean,
    ) {
        val options = client.options ?: return
        if (options.hudHidden != hudHidden) {
            options.hudHidden = hudHidden
            options.write()
            println(if (hudHidden) "Hid hud" else "Showed hud")
        }
    }

    private fun setMaxFPSToUnlimited(client: MinecraftClient) {
        val options = client.options ?: return
        if (options.maxFps < 260) { // unlimited
            options.maxFps = 260
            client.window.setFramerateLimit(260)
            options.write()
            println("Set max fps to 260")
        }
    }

    private fun setFovEffectDisabled(client: MinecraftClient) {
        val options = client.options ?: return
        if (options.fovEffectScale != 0.0f) {
            options.fovEffectScale = 0.0f
            options.write()
            println("Disabled fov effect")
        }
    }
}
