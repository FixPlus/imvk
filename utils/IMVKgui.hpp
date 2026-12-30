#pragma once

#include "IMVKBuffers.hpp"
#include "IMVKPipeline.hpp"
#include "IMVKWindow.hpp"

#include "imvk/graph/Workloads.hpp"

#include "imgui.h"

#include <boost/compat/function_ref.hpp>

namespace imvk::utils {

class GUIPlatform;

class GUI final {
public:
  enum class InputMode { automatic, window };
  GUI(Window &window, GraphicsEngine &engine, CopyEngine &ce,
      ShaderLoader &loader);

  // Window UI keeps its input when rendering into an intermediate image.
  // Automatic mode follows the logical presentation source, including final
  // copies from offscreen storage. Embedded scene previews stay noninteractive.
  void updateRenderingInfo(const imvk::graph::RenderingInfo &info,
                           const imvk::graph::FramebufferInfo &fbInfo,
                           InputMode input = InputMode::automatic);

  template <typename ImageDescriptor>
  std::pair<ImTextureID, StageSet<MaterialStage>>
  addImage(ImageDescriptor &&image) {
    StageSetBuilder<MaterialStage> builder{m_engine, m_materialLayout};
    builder.addDescriptorSet(/* set id */ 3)
        .addDescriptor(std::forward<ImageDescriptor>(image), /* binding id*/ 0);
    auto ret = m_images.emplace_back(std::move(builder));
    return std::make_pair(m_toTexId(ret), ret);
  }

  void removeImage(ImTextureID id) {
    auto found = std::ranges::find_if(
        m_images, [id](auto &&image) { return m_toTexId(image) == id; });
    if (found != m_images.end()) {
      m_images.erase(found);
    }
  }

  static void setNoAlpha();
  static void setAlpha();
  static void filterLinear();
  static void filterNearest();
  static void reset();

  void gui(boost::compat::function_ref<void(void)> recorder);

  void draw(PipelineManager &pipeMngr, vkw::RenderPassRecorder &commands,
            const imvk::Frame &frame);
  ~GUI();

private:
  struct RenderState {
    GUI *gui;
    PipelineManager *pipeMngr;
  };
  struct VertexInfo
      : public vkw::AttributeBase<vkw::VertexAttributeType::VEC2F,
                                  vkw::VertexAttributeType::VEC2F,
                                  vkw::VertexAttributeType::RGBA8_UNORM>,
        public ImDrawVert {
    VertexInfo(ImDrawVert vert = {}) : ImDrawVert(vert) {}
  };
  void m_actualizeTexture(ImTextureData &tex);
  static ImTextureID m_toTexId(StageSet<MaterialStage> set);
  static StageSet<MaterialStage> m_getSetForTex(ImTextureID id);

  void m_fillBuffers(const imvk::Frame &frame);

  GraphicsEngine &m_engine;
  CopyEngine &m_ce;
  ShaderLoader &m_sl;
  Window &m_window;
  struct ContextDeleter {
    void operator()(ImGuiContext *ctx) const;
  };
  std::unique_ptr<ImGuiContext, ContextDeleter> m_ctx;
  std::unique_ptr<GUIPlatform> m_platform;
  StageSet<GeometryStage> m_geometry;
  StageSet<ProjectionStage> m_proj;
  StageLayout<MaterialStage> m_materialLayout;
  struct Lightings {
    Lightings(GraphicsEngine &engine, ShaderLoader &sl,
              const imvk::graph::RenderingInfo &info);
    struct Samplers {
      StageSet<LightingStage> linear;
      StageSet<LightingStage> nearest;
    };
    Samplers alpha;
    Samplers noAlpha;
  };
  std::optional<Lightings> m_lightings;
  std::vector<StageSet<MaterialStage>> m_images;
  using VertexBuffer = VertexBuffer<VertexInfo, fon_type::swap_mut>;
  VertexBuffer m_vertices;
  using IndexBuffer = IndexBuffer<VK_INDEX_TYPE_UINT16, fon_type::swap_mut>;
  IndexBuffer m_indices;
};
} // namespace imvk::utils
