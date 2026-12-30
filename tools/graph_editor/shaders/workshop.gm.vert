#version 450
#extension GL_GOOGLE_include_directive : require
#include "GeomProjInterface.h.glsl"
WorldVertexInfo Geometry() {
  vec2 points[6] = vec2[](vec2(0, 0), vec2(1, 0), vec2(1, 1), vec2(0, 0),
                          vec2(1, 1), vec2(0, 1));
  vec2 uv = points[gl_VertexIndex];
  WorldVertexInfo v;
  v.position = vec3((uv.x - .5) * 6., uv.y * 3.5 + 1., 2.);
  v.normal = vec3(0, 0, 1);
  v.tangent = vec4(1, 0, 0, 1);
  v.UVW = vec3(uv, 0);
  v.color = vec4(1);
  return v;
}
