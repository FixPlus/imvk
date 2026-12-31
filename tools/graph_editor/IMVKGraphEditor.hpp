
#pragma once

#include "IMVKPipeline.hpp"
#include "IMVKScene.hpp"
#include "IMVKShaderLoader.hpp"
#include "IMVKgui.hpp"

#include "imvk/copy/Engine.hpp"
#include "imvk/graph/Runtime.hpp"
#include "imvk/graph/WorkloadRegistry.hpp"
#include "imvk/graph/Workloads.hpp"
#include "imvk/graphics/Engine.hpp"

#include <map>
#include <optional>
#include <string>

namespace ax::NodeEditor {
struct EditorContext;
}

namespace imvk::utils {

class GraphScene : public imvk::graph::MatScene {
public:
  GraphScene(const RuntimeEnvironment &me,
             const imvk::graph::Scene::RuntimeInfo &sceneInfo, auto &&onGui)
      : m_gui(me.window(), me.engine(), me.copyEngine(), me.shaderLoader()),
        m_pp(me.pipelinePool()), m_onGui(std::forward<decltype(onGui)>(onGui)) {
    assert(sceneInfo.descriptors.size() <= 1);
    if (!sceneInfo.descriptors.empty())
      std::tie(m_resultID, std::ignore) =
          m_gui.addImage(sceneInfo.descriptors.front().descriptor);
    m_gui.updateRenderingInfo(sceneInfo.renderingInfo,
                              sceneInfo.framebufferInfo,
                              GUI::InputMode::window);
  }
  static imvk::graph::Scene get(auto &&onGui, bool preview = true) {
    imvk::graph::Scene ret;

    ret.attachments.push_back(
        imvk::ir::colorAttachment(imvk::ir::LoadOp::clear));
    if (preview)
      ret.descriptors.emplace_back(imvk::ir::sampledImage());
    ret.materialize = [onGui = std::move(onGui)](
                          const imvk::graph::RuntimeEnvironment &envBase,
                          const imvk::graph::Scene::RuntimeInfo &sceneInfo) {
      assert(dynamic_cast<const imvk::utils::RuntimeEnvironment *>(&envBase));
      auto &env = static_cast<const imvk::utils::RuntimeEnvironment &>(envBase);
      return std::make_unique<GraphScene>(env, sceneInfo, onGui);
    };
    return ret;
  }
  void onDraw(vkw::RenderPassRecorder &commands, const Frame &frame) override {
    PipelineManager mng{m_pp, commands, frame};
    m_gui.gui([this, &frame]() { m_onGui(*this, frame); });
    m_gui.draw(mng, commands, frame);
  }

  ImTextureID resultBuffer() const { return m_resultID; }

private:
  GUI m_gui;
  PipelinePool &m_pp;
  std::function<void(GraphScene &, const Frame &)> m_onGui;
  ImTextureID m_resultID{};
};

class GraphEditor {
public:
  using SceneTable =
      std::map<std::string, std::reference_wrapper<const imvk::graph::Scene>>;
  using ComputeContextTable =
      std::map<std::string,
               std::reference_wrapper<const imvk::graph::ComputeContext>>;

  // Extra records expose host/command workloads as well as typed scene/compute
  // choices.
  GraphEditor(
      const RuntimeEnvironment &me,
      mlir::OwningOpRef<mlir::ModuleOp> initialModule,
      SceneTable availableScenes = {},
      ComputeContextTable availableComputeContexts = {},
      std::map<std::string, graph::WorkloadRegistry::Record> workloads = {});
  ~GraphEditor();
  class RecordingCancelled : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
  };
  void onRecord(vkw::BufferRecorder &commands, const Frame &frame);
  vkw::SubmitInfo execute(const Frame &frame);
  // Bounded example acceptance exercises the same editor commit/swap path.
  void requestValidationEdit(unsigned step);

private:
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};

} // namespace imvk::utils
