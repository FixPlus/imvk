#version 450
#extension GL_GOOGLE_include_directive : require
#include "MaterialLightingInterface.h.glsl"
SurfaceInfo Material() {
  return SurfaceInfo(vec4(1), vec3(0), vec3(0), vec3(0), vec3(0), 0., 1.);
}
