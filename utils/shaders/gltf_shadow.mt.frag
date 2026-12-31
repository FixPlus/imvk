#version 450
#extension GL_GOOGLE_include_directive : require
#include "MaterialLightingInterface.h.glsl"
layout(location = 0) in vec4 inColor;
layout(location = 1) in vec3 inUVW;
layout(set = 3, binding = 0) uniform sampler2D baseColorTexture;
layout(set = 3, binding = 5) uniform MaterialData {
  vec4 baseColorFactor;
  vec4 emissiveFactor;
  vec4 pbrFactors;
  vec4 alpha;
} material;
SurfaceInfo Material() {
  if (material.alpha.x > .5 &&
      inColor.a * material.baseColorFactor.a *
              texture(baseColorTexture, inUVW.xy).a < material.alpha.y)
    discard;
  return SurfaceInfo(vec4(1), vec3(0), vec3(0), vec3(0), vec3(0), 0., 1.);
}
