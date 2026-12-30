#pragma once
#include "IMVKAssets.hpp"
#include "imvk/copy/Engine.hpp"
#include "imvk/graph/Runtime.hpp"
#include "imvk/graph/Workloads.hpp"

#include "IMVKPipeline.hpp"
#include "IMVKShaderLoader.hpp"
#include "IMVKWindow.hpp"

namespace imvk::utils {

class RuntimeEnvironment : public imvk::graph::RuntimeEnvironment {
public:
  RuntimeEnvironment(GraphicsEngine &engine, Window &window)
      : imvk::graph::RuntimeEnvironment(engine), m_window(window),
        m_ce(engine.context(), {}), m_pp(engine, /*cache size*/ 100),
        m_sl(engine, ShaderLoaderCreateInfo{.shaderDirectory =
                                                assetsDir() / "shaders"}) {}

  Window &window() const { return m_window; }
  CopyEngine &copyEngine() const { return m_ce; }
  PipelinePool &pipelinePool() const { return m_pp; }
  ShaderLoader &shaderLoader() const { return m_sl; }
  // Optional application controls, called inside the editor's ImGui frame.
  virtual void onGui() const {}

private:
  Window &m_window;
  mutable CopyEngine m_ce;
  mutable PipelinePool m_pp;
  mutable ShaderLoader m_sl;
};

} // namespace imvk::utils
