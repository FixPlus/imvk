#extension GL_EXT_samplerless_texture_functions : require
layout(local_size_x = 16, local_size_y = 16) in;
layout(set = 0, binding = 0) uniform texture2D inputA;
layout(set = 0, binding = 1) uniform texture2D inputB;
layout(set = 0, binding = 2) uniform texture2D inputC;
layout(rgba32f, set = 0, binding = 3) uniform writeonly image2D target;
layout(set = 0, binding = 4) uniform Parameters { vec4 value; }
parameters;
vec4 sampleA(vec2 uv) {
  ivec2 size = textureSize(inputA, 0);
  return texelFetch(inputA, clamp(ivec2(uv * size), ivec2(0), size - 1), 0);
}
vec4 sampleB(vec2 uv) {
  ivec2 size = textureSize(inputB, 0);
  return texelFetch(inputB, clamp(ivec2(uv * size), ivec2(0), size - 1), 0);
}
vec4 sampleC(vec2 uv) {
  ivec2 size = textureSize(inputC, 0);
  return texelFetch(inputC, clamp(ivec2(uv * size), ivec2(0), size - 1), 0);
}
vec3 toneMap(vec3 color) {
  // Fitted filmic curve. Keep this output linear: conversion to an sRGB image
  // format encodes display values without an additional shader gamma step.
  color = max(color, vec3(0));
  return clamp((color * (2.51 * color + .03)) /
                   (color * (2.43 * color + .59) + .14), 0., 1.);
}
void main() {
  ivec2 p = ivec2(gl_GlobalInvocationID.xy), size = imageSize(target);
  if (any(greaterThanEqual(p, size)))
    return;
  vec2 uv = (vec2(p) + .5) / vec2(size);
  vec3 color = sampleA(uv).rgb;
#if WORKSHOP_EFFECT == 0
  color = vec3(0);
  for (int i = -4; i <= 4; ++i)
    color +=
        sampleA(uv + vec2(1, 0) * float(i) / vec2(textureSize(inputA, 0))).rgb /
        9.;
#elif WORKSHOP_EFFECT == 1
  color = vec3(0);
  for (int i = -4; i <= 4; ++i)
    color +=
        sampleA(uv + vec2(0, 1) * float(i) / vec2(textureSize(inputA, 0))).rgb /
        9.;
#elif WORKSHOP_EFFECT == 2
  color *= smoothstep(.7, 1.7, max(color.r, max(color.g, color.b)));
#elif WORKSHOP_EFFECT == 3
  vec3 original = toneMap(color * parameters.value.x * .001);
  vec3 finished =
      toneMap((color + sampleB(uv).rgb * .08) * parameters.value.x * .001);
  color = uv.x < .5 ? original : finished;
  if (abs(uv.x - .5) < .002)
    color = vec3(0, 1, 1);
#elif WORKSHOP_EFFECT == 4
  color += sampleB(uv).rgb * .08;
  color *= parameters.value.x * .001;
  color = toneMap(color);
  if (uv.x > .77 && uv.y > .76)
    color = sampleC((uv - vec2(.77, .76)) / vec2(.23, .24)).rgb;
#elif WORKSHOP_EFFECT == 5
  float depth = sampleA(uv).r;
  vec3 normal = sampleB(uv).rgb;
  color = uv.x < .5 ? vec3(pow(clamp(1. - depth, 0., 1.), .25)) : normal;
#elif WORKSHOP_EFFECT == 6
  color = vec3(1) - clamp(color, 0., 1.);
#elif WORKSHOP_EFFECT == 7
  vec3 sum = vec3(0);
  for (int y = 0; y < 4; ++y)
    for (int x = 0; x < 4; ++x)
      sum += sampleA((vec2(p) + (vec2(x, y) + .5) / 4.) / vec2(size)).rgb;
  float luminance = dot(sum / 16., vec3(.2126, .7152, .0722));
  color = vec3(luminance);
#elif WORKSHOP_EFFECT == 8
  float t = parameters.value.x * .00035;
  vec2 q = (uv - .5) * vec2(float(size.x) / size.y, 1.);
  float rings = .5 + .5 * cos(length(q) * 44. - t * 5.);
  float bands = .5 + .5 * sin(q.x * 19. + sin(q.y * 13. + t) * 2. - t * 2.);
  float palette = fract(rings * .55 + bands * .35 + t * .06);
  color = (.5 + .5 * cos(vec3(0, 2.1, 4.2) + palette * 6.283) +
           sampleA(vec2(palette, .5)).rgb * .12) *
          (.15 + pow(rings, 14.) * 3. + pow(bands, 24.) * 2.);
#elif WORKSHOP_EFFECT == 9
  color = floor(clamp(color, 0., 1.) * 5.) / 5.;
#elif WORKSHOP_EFFECT == 10
  color = color.brg;
#elif WORKSHOP_EFFECT == 11
  color = vec3(1. - clamp(color.r, 0., 1.));
#endif
  // Keep a common descriptor signature for every interchangeable effect.
  if (parameters.value.x < 0.)
    color += sampleB(uv).rgb + sampleC(uv).rgb;
  imageStore(target, p, vec4(color, 1));
}
