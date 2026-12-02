#pragma once
#include "cross_gl.h"
#include <cstdio>

// Minecraft 1.16.5 renders through a legacy OpenGL 2.1 context (macOS caps
// legacy contexts at GLSL 1.20), while 1.17+ use a 3.2+ core profile. Shaders
// and vertex-array objects in this directory pick the legacy path only when the
// current context cannot compile GLSL 1.30+.
inline bool isLegacyGLSLContext() {
    const char *version =
        reinterpret_cast<const char *>(glGetString(GL_SHADING_LANGUAGE_VERSION)
        );
    int major = 0;
    int minor = 0;
    if (version == nullptr || sscanf(version, "%d.%d", &major, &minor) != 2) {
        return false;
    }
    return major == 1 && minor < 30;
}
