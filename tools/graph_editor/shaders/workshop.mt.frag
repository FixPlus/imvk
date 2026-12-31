#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_samplerless_texture_functions : require
#include "MaterialLightingInterface.h.glsl"
layout(location = 1) in vec3 uvw;
layout(location = 2) in vec3 position;
layout(location = 3) in vec3 normal;
layout(location = 4) in vec3 viewPosition;
layout(set = 3, binding = 0) uniform texture2D pattern;
SurfaceInfo Material() {
  SurfaceInfo s;
  ivec2 size = textureSize(pattern, 0);
  s.albedo =
      texelFetch(pattern, clamp(ivec2(uvw.xy * size), ivec2(0), size - 1), 0);
  s.normal = normal;
  s.cameraOffset = viewPosition;
  s.position = position;
  s.emissive = s.albedo.rgb * 5.5;
  s.metallic = .25;
  s.roughness = .3;
  return s;
}
