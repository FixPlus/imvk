

struct SurfaceInfo {
  vec4 albedo;
  vec3 normal;
  vec3 cameraOffset;
  vec3 position;
  vec3 emissive;
  float metallic;
  float roughness;
};

SurfaceInfo Material();
void Lighting(SurfaceInfo surfaceInfo);
