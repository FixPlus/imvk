#include "IMVKBuffers.hpp"
#include "IMVKDevice.hpp"
#include "IMVKGraphEditor.hpp"
#include "IMVKModel.hpp"
#include "IMVKPipeline.hpp"
#include "IMVKScene.hpp"
#include "IMVKShaderLoader.hpp"
#include "IMVKTexture.hpp"
#include "IMVKWindow.hpp"
#include "IMVKgui.hpp"
#include "Shadow.hpp"
#include "Workshop.hpp"

#include "imvk/base/Context.hpp"
#include "imvk/base/Frame.hpp"
#include "imvk/copy/Engine.hpp"
#include "imvk/graph/Runtime.hpp"
#include "imvk/graph/Workloads.hpp"
#include "imvk/graphics/Engine.hpp"

#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/Workloads.hpp"

#include <vkw/UniformBuffer.hpp>

#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/glm.hpp>

#include <algorithm>
#include <atomic>
#include <boost/scope/scope_fail.hpp>
#include <charconv>
#include <cmath>
#include <iostream>

std::atomic<size_t> totalAllocations;
std::atomic<size_t> totalFrees;
std::atomic<size_t> totalAllocated;

void *operator new(size_t size) {
  void *p = malloc(size);
  if (!p)
    throw std::bad_alloc{};
  totalAllocations.fetch_add(1ull, std::memory_order_relaxed);
  totalAllocated.fetch_add(size, std::memory_order_relaxed);
  return p;
}

void *operator new[](size_t size) {
  void *p = malloc(size);
  if (!p)
    throw std::bad_alloc{};
  totalAllocations.fetch_add(1ull, std::memory_order_relaxed);
  totalAllocated.fetch_add(size, std::memory_order_relaxed);
  return p;
}

void operator delete(void *p) noexcept {
  free(p);
  totalFrees.fetch_add(1u, std::memory_order_relaxed);
}

void operator delete[](void *p) noexcept {
  free(p);
  totalFrees.fetch_add(1u, std::memory_order_relaxed);
}

struct VertexInfo : public vkw::AttributeBase<vkw::VertexAttributeType::VEC2F,
                                              vkw::VertexAttributeType::VEC3F,
                                              vkw::VertexAttributeType::VEC2F> {
  float pos[2];
  float color[3];
  float uv[2];
};

struct Pos2D {
  float x = 0;
  float y = 0;
};
struct MyUniform {
  float vals[4];
};
using imvk::utils::UniformBuffer;
using imvk::utils::VertexBuffer;

std::array<VertexInfo, 3> getVerticesForFrame(float time, Pos2D pos,
                                              float scale) {
  std::array<VertexInfo, 3> ret;
  float phaseOffset = 0.0f;
  constexpr float period = 1.5;
  constexpr float pi = 3.141592f;
  const auto phase = time * 2.0f * pi / period;
  std::array<float, 9> colorTable{1.0f, 0.0f, 0.0f, 0.0f, 1.0f,
                                  1.0f, 1.0f, 0.0f, 1.0f};

  for (auto &&i : std::ranges::iota_view{0u, 3u}) {
    auto &vertex = ret[i];
    vertex.pos[0] = pos.x + std::cos(phase + phaseOffset) * scale;
    vertex.pos[1] = pos.y + std::sin(phase + phaseOffset) * scale;
    vertex.uv[0] = (vertex.pos[0] + 1.0) / 2.0;
    vertex.uv[1] = (vertex.pos[1] + 1.0) / 2.0;

    std::copy(std::next(colorTable.begin(), i * 3),
              std::next(colorTable.begin(), (i + 1) * 3), vertex.color);
    phaseOffset += 2.0f * pi / 3.0f;
  }
  return ret;
}

class AllocLogger {
public:
  AllocLogger() = default;

  void stamp(unsigned framesPassed) {
    auto newAllocAcc = totalAllocations.load(std::memory_order_relaxed);
    auto newFreeAcc = totalFrees.load(std::memory_order_relaxed);
    auto newSizeAllocAcc = totalAllocated.load(std::memory_order_relaxed);

    std::cout << "a: "
              << static_cast<double>(newAllocAcc - allocAcc) /
                     static_cast<double>(framesPassed)
              << ", f: "
              << static_cast<double>(newFreeAcc - freeAcc) /
                     static_cast<double>(framesPassed)
              << ", b: "
              << static_cast<double>(newSizeAllocAcc - sizeAllocAcc) /
                     static_cast<double>(framesPassed)
              << std::endl;
    allocAcc = newAllocAcc;
    freeAcc = newFreeAcc;
    sizeAllocAcc = newSizeAllocAcc;
  }

private:
  size_t allocAcc = 0;
  size_t freeAcc = 0;
  size_t sizeAllocAcc = 0;
};

class ChannelShuffleComputeContext final
    : public imvk::graph::MatComputeContext {
public:
  ChannelShuffleComputeContext(
      const imvk::utils::RuntimeEnvironment &env,
      const imvk::graph::ComputeContext::RuntimeInfo &computeInfo)
      : m_image([&]() {
          assert(computeInfo.descriptors.size() == 1);
          const auto *image = computeInfo.descriptors.front().image();
          assert(image);
          return *image;
        }()),
        m_layout(env.engine(), env.shaderLoader(), "channel_shuffle"),
        m_stageSet([&]() {
          auto builder = imvk::StageSetBuilder{env.engine(), m_layout};
          builder.addDescriptorSet(0).addDescriptor(
              computeInfo.descriptors.front().descriptor, 0);
          return builder;
        }()),
        m_pipeline(env.engine(), imvk::utils::ComputePipelineLayout(
                                     env.engine(), 0, m_layout)) {}

  static imvk::graph::ComputeContext get() {
    imvk::graph::ComputeContext ret{};
    ret.descriptors.emplace_back(imvk::ir::storageImage(true));
    ret.materialize =
        [](const imvk::graph::RuntimeEnvironment &envBase,
           const imvk::graph::ComputeContext::RuntimeInfo &computeInfo) {
          assert(
              dynamic_cast<const imvk::utils::RuntimeEnvironment *>(&envBase));
          const auto &env =
              static_cast<const imvk::utils::RuntimeEnvironment &>(envBase);
          return std::make_unique<ChannelShuffleComputeContext>(env,
                                                                computeInfo);
        };
    return ret;
  }

  void onCompute(vkw::ComputePassRecorder &commands,
                 const imvk::Frame &frame) override {
    const auto &pipeline = m_pipeline->use(frame);
    const auto layout = m_pipeline.layout();
    const auto &pipelineLayout = layout->use(frame);
    const auto descriptorSet = m_stageSet.getSet(0);
    const auto &set = *descriptorSet->use(frame);
    const auto extents = m_image->info().extent;

    commands.bindPipeline(pipeline);
    commands.bindDescriptorSet(pipelineLayout, VK_PIPELINE_BIND_POINT_COMPUTE,
                               set, 0);
    commands.dispatch((extents.width + 15) / 16, (extents.height + 15) / 16, 1);
  }

private:
  imvk::graph::MatImage m_image;
  imvk::StageLayout<imvk::utils::ComputeStage> m_layout;
  imvk::StageSet<imvk::utils::ComputeStage> m_stageSet;
  imvk::utils::ComputePipeline m_pipeline;
};

static imvk::StageSet<imvk::utils::GeometryStage>
someCoolGeometry(imvk::GraphicsEngine &graphicsEngine,
                 imvk::utils::Window &window,
                 imvk::utils::ShaderLoader &shaderLoader) {
  auto myUniform = UniformBuffer<MyUniform, imvk::fon_type::swap_mut>(
      graphicsEngine,
      [&](const imvk::Frame &f, vkw::UniformBuffer<MyUniform> &u) {
        MyUniform uniValue;
        uniValue.vals[0] =
            std::sin(window.clock().totalTime().count() / 593.0) * 0.5 + 0.5;
        uniValue.vals[1] =
            std::cos(window.clock().totalTime().count() / 769.0 + 1.0) * 0.5 +
            0.5;
        uniValue.vals[2] =
            std::sin(window.clock().totalTime().count() / 947.0 + 2.0) * 0.5 +
            0.5;
        u.mapped().front() = uniValue;
        u.flush();
      });

  auto vsbuilder = imvk::StageSetBuilder{
      graphicsEngine, imvk::StageLayout<imvk::utils::GeometryStage>(
                          graphicsEngine, shaderLoader, "box",
                          std::make_unique<vkw::VertexInputStateCreateInfo<
                              vkw::per_vertex<VertexInfo, 0>>>())};
  vsbuilder.addDescriptorSet(1).addDescriptor(myUniform, 0);
  return vsbuilder;
}

class OffscreenScene : public imvk::graph::MatScene {
public:
  OffscreenScene(imvk::GraphicsEngine &ge, imvk::CopyEngine &ce,
                 imvk::utils::ShaderLoader &sl, imvk::utils::PipelinePool &pp,
                 imvk::utils::Window &window,
                 const imvk::graph::Scene::RuntimeInfo &sceneInfo)
      : m_ge(ge), m_sl(sl), m_pp(pp),
        m_geometry(someCoolGeometry(ge, window, sl)),
        m_projection(imvk::StageSetBuilder{
            ge, imvk::StageLayout<imvk::utils::ProjectionStage>(ge, sl,
                                                                "identity")}),
        m_materialTexture(ge, imvk::utils::Texture::load(
                                  ge, ce, imvk::utils::assetsDir() / "image2")),
        m_material([&]() {
          auto layout = imvk::StageLayout<imvk::utils::MaterialStage>(
              ge, sl, "textured", vkw::RasterizationStateCreateInfo{});
          auto builder = imvk::StageSetBuilder{ge, layout};
          builder.addDescriptorSet(3).addDescriptor(
              imvk::utils::SampledView(ge, m_materialTexture), 0);
          return builder;
        }()),
        m_vertices(
            ge, 3,
            [&](const imvk::Frame &f, vkw::VertexBuffer<VertexInfo> &vbuf) {
              std::ranges::copy(
                  getVerticesForFrame(-window.clock().totalTime().count() /
                                          1000.0,
                                      Pos2D{}, /* scale */ 3.0f),
                  vbuf.mapped().begin());
              vbuf.flush();
            }) {
    m_lighting = imvk::StageSetBuilder{
        m_ge, imvk::StageLayout<imvk::utils::LightingStage>(
                  m_ge, m_sl, "identity", sceneInfo.renderingInfo)};
  }
  static imvk::graph::Scene get() {
    imvk::graph::Scene ret{};

    ret.attachments.push_back(
        imvk::ir::colorAttachment(imvk::ir::LoadOp::clear));
    ret.materialize = [](const imvk::graph::RuntimeEnvironment &envBase,
                         const imvk::graph::Scene::RuntimeInfo &sceneInfo) {
      assert(dynamic_cast<const imvk::utils::RuntimeEnvironment *>(&envBase));
      auto &env = static_cast<const imvk::utils::RuntimeEnvironment &>(envBase);
      return std::make_unique<OffscreenScene>(
          env.engine(), env.copyEngine(), env.shaderLoader(),
          env.pipelinePool(), env.window(), sceneInfo);
    };
    return ret;
  }
  void onDraw(vkw::RenderPassRecorder &commands,
              const imvk::Frame &frame) override {
    imvk::utils::PipelineManager mng{m_pp, commands, frame};
    mng.bind(m_geometry, m_projection, m_material, m_lighting);
    mng.bindPipeline();
    auto &vtx = m_vertices->use(frame);
    commands.bindVertexBuffer(vtx, 0, 0);
    commands.draw(vtx.size(), 1u);
  }

private:
  imvk::GraphicsEngine &m_ge;
  imvk::utils::ShaderLoader &m_sl;
  imvk::utils::PipelinePool &m_pp;
  imvk::StageSet<imvk::utils::GeometryStage> m_geometry;
  imvk::StageSet<imvk::utils::ProjectionStage> m_projection;
  imvk::utils::Texture m_materialTexture;
  imvk::StageSet<imvk::utils::MaterialStage> m_material;
  imvk::StageSet<imvk::utils::LightingStage> m_lighting = nullptr;
  VertexBuffer<VertexInfo, imvk::fon_type::swap_mut> m_vertices;
};

class FirstPersonCamera {
public:
  struct Uniform {
    glm::mat4 viewProjection{1.0f};
    glm::vec4 position{0.0f};
  };

  FirstPersonCamera(imvk::GraphicsEngine &engine, imvk::utils::Window &window,
                    imvk::utils::ShaderLoader &shaderLoader)
      : m_window(window),
        m_uniform(
            engine,
            [this](const imvk::Frame &, vkw::UniformBuffer<Uniform> &buffer) {
              buffer.mapped().front() = m_uniformData();
              buffer.flush();
            }),
        m_projection([&]() {
          auto layout = imvk::StageLayout<imvk::utils::ProjectionStage>(
              engine, shaderLoader, "perspective");
          auto builder = imvk::StageSetBuilder{engine, layout};
          builder.addDescriptorSet(2).addDescriptor(m_uniform, 0);
          return imvk::StageSet<imvk::utils::ProjectionStage>(
              std::move(builder));
        }()) {}

  FirstPersonCamera(const FirstPersonCamera &) = delete;
  FirstPersonCamera &operator=(const FirstPersonCamera &) = delete;

  ~FirstPersonCamera() {
    if (m_looking)
      m_window.enableCursor();
  }

  void update() {
    auto *handle = m_window.rawHandle();
    const bool lookButtonDown =
        glfwGetMouseButton(handle, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
    if (lookButtonDown && !m_lookButtonDown &&
        !ImGui::GetIO().WantCaptureMouse) {
      m_window.disableCursor();
      glfwGetCursorPos(handle, &m_lastCursorX, &m_lastCursorY);
      m_looking = true;
    } else if (!lookButtonDown && m_lookButtonDown) {
      m_window.enableCursor();
      m_looking = false;
    }
    m_lookButtonDown = lookButtonDown;

    if (m_looking) {
      double cursorX = 0.0;
      double cursorY = 0.0;
      glfwGetCursorPos(handle, &cursorX, &cursorY);
      m_yaw += static_cast<float>(cursorX - m_lastCursorX) * m_mouseSensitivity;
      m_pitch -=
          static_cast<float>(cursorY - m_lastCursorY) * m_mouseSensitivity;
      m_pitch = std::clamp(m_pitch, -m_pitchLimit, m_pitchLimit);
      m_lastCursorX = cursorX;
      m_lastCursorY = cursorY;
    }

    if (ImGui::GetIO().WantCaptureKeyboard)
      return;

    const auto deltaSeconds = static_cast<float>(
        std::min(m_window.clock().frameTime().count() / 1000.0, 0.1));
    const auto speed = glfwGetKey(handle, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS
                           ? m_fastSpeed
                           : m_moveSpeed;
    const auto distance = speed * deltaSeconds;
    const auto forward = m_forward();
    const auto right = glm::normalize(glm::cross(forward, m_worldUp));
    if (glfwGetKey(handle, GLFW_KEY_W) == GLFW_PRESS)
      m_position += forward * distance;
    if (glfwGetKey(handle, GLFW_KEY_S) == GLFW_PRESS)
      m_position -= forward * distance;
    if (glfwGetKey(handle, GLFW_KEY_D) == GLFW_PRESS)
      m_position += right * distance;
    if (glfwGetKey(handle, GLFW_KEY_A) == GLFW_PRESS)
      m_position -= right * distance;
    if (glfwGetKey(handle, GLFW_KEY_SPACE) == GLFW_PRESS)
      m_position += m_worldUp * distance;
    if (glfwGetKey(handle, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS)
      m_position -= m_worldUp * distance;
  }

  imvk::StageSet<imvk::utils::ProjectionStage> projection() const {
    return m_projection;
  }

private:
  glm::vec3 m_forward() const {
    return glm::normalize(glm::vec3{std::cos(m_pitch) * std::cos(m_yaw),
                                    std::sin(m_pitch),
                                    std::cos(m_pitch) * std::sin(m_yaw)});
  }

  Uniform m_uniformData() const {
    const auto [width, height] = m_window.getSize();
    const auto aspect = static_cast<float>(std::max(width, 1)) /
                        static_cast<float>(std::max(height, 1));
    auto projection =
        glm::perspectiveRH_ZO(glm::radians(60.0f), aspect, 0.1f, 200.0f);
    projection[1][1] *= -1.0f;
    const auto view =
        glm::lookAtRH(m_position, m_position + m_forward(), m_worldUp);
    return {.viewProjection = projection * view,
            .position = glm::vec4{m_position, 1.0f}};
  }

  static constexpr glm::vec3 m_worldUp{0.0f, 1.0f, 0.0f};
  static constexpr float m_moveSpeed = 5.0f;
  static constexpr float m_fastSpeed = 15.0f;
  static constexpr float m_mouseSensitivity = 0.0025f;
  static constexpr float m_pitchLimit = glm::radians(89.0f);

  imvk::utils::Window &m_window;
  glm::vec3 m_position{0.0f, 4.0f, 16.0f};
  float m_yaw = glm::radians(-90.0f);
  float m_pitch = 0.0f;
  double m_lastCursorX = 0.0;
  double m_lastCursorY = 0.0;
  bool m_lookButtonDown = false;
  bool m_looking = false;
  UniformBuffer<Uniform, imvk::fon_type::swap_mut> m_uniform;
  imvk::StageSet<imvk::utils::ProjectionStage> m_projection;
};

static_assert(sizeof(FirstPersonCamera::Uniform) == sizeof(float) * 20);

class DirectionalLight {
public:
  struct Uniform {
    glm::vec4 direction{0.0f, -1.0f, 0.0f, 0.0f};
    glm::vec4 colorIntensity{1.0f};
    glm::vec4 ambientColorIntensity{1.0f};
    glm::mat4 shadowViewProjection{1.0f};
    glm::vec4 shadowParameters{0.0f};
  };

  DirectionalLight(imvk::GraphicsEngine &engine,
                   imvk::utils::ShaderLoader &shaderLoader,
                   imvk::utils::GLTFModel::Bounds bounds)
      : m_bounds(bounds),
        m_uniform(
            engine,
            [this](const imvk::Frame &, vkw::UniformBuffer<Uniform> &buffer) {
              buffer.mapped().front() = m_data;
              buffer.flush();
            }),
        m_shadowUniform(engine,
                        [this](const imvk::Frame &, auto &buffer) {
                          buffer.mapped().front() = m_shadowData;
                          buffer.flush();
                        }),
        m_projection([&]() {
          auto layout = imvk::StageLayout<imvk::utils::ProjectionStage>(
              engine, shaderLoader, "perspective");
          auto builder = imvk::StageSetBuilder{engine, layout};
          builder.addDescriptorSet(2).addDescriptor(m_shadowUniform, 0);
          return imvk::StageSet<imvk::utils::ProjectionStage>(
              std::move(builder));
        }()) {
    update();
  }

  DirectionalLight(const DirectionalLight &) = delete;
  DirectionalLight &operator=(const DirectionalLight &) = delete;

  void onGui() {
    ImGui::Begin("directional light");
    ImGui::ColorEdit3("Color", &m_color.x);
    ImGui::DragFloat("Intensity", &m_intensity, 0.05f, 0.0f, 100.0f, "%.2f");
    ImGui::DragFloat3("Direction", &m_direction.x, 0.01f, -1.0f, 1.0f, "%.2f");
    ImGui::TextUnformatted("Direction indicates light-ray travel");
    ImGui::SeparatorText("Ambient light");
    ImGui::ColorEdit3("Ambient color", &m_ambientColor.x);
    ImGui::DragFloat("Ambient intensity", &m_ambientIntensity, 0.01f, 0.0f,
                     10.0f, "%.2f");
    ImGui::SeparatorText("Shadow map");
    ImGui::Checkbox("Cast shadows", &m_shadows);
    ImGui::DragFloat("Depth bias", &m_depthBias, .00001f, 0.f, .01f, "%.5f");
    ImGui::DragFloat("Normal bias (texels)", &m_normalBias, .05f, 0.f, 4.f,
                     "%.2f");
    ImGui::TextUnformatted("2048 x 2048, 3 x 3 PCF. Preview output: shadow");
    ImGui::End();
  }

  auto uniform() const { return m_uniform; }
  auto projection() const { return m_projection; }
  void setDirection(glm::vec3 direction) { m_direction = direction; }
  void setShadows(bool enabled) { m_shadows = enabled; }

  // Snapshot once before recording. Both passes see the same light even when
  // controls are edited by the final GUI pass or the graph is recompiled.
  void update() {
    auto direction = m_direction;
    if (glm::dot(direction, direction) < 0.0001f)
      direction = glm::vec3{0.0f, -1.0f, 0.0f};
    else
      direction = glm::normalize(direction);
    if (direction != m_shadowDirection) {
      const auto camera = imvk::utils::directionalShadowCamera(
          glm::min(m_bounds.min, glm::vec3(-3.f, 1.f, 2.f)),
          glm::max(m_bounds.max, glm::vec3(3.f, 4.5f, 2.f)), direction);
      m_shadowData = {camera.viewProjection, glm::vec4(camera.position, 1.f)};
      m_worldTexelSize = camera.worldTexelSize;
      m_shadowDirection = direction;
    }
    m_data = {.direction = glm::vec4{direction, 0.0f},
              .colorIntensity = glm::vec4{glm::max(m_color, glm::vec3{0.0f}),
                                          std::max(m_intensity, 0.0f)},
              .ambientColorIntensity =
                  glm::vec4{glm::max(m_ambientColor, glm::vec3{0.0f}),
                            std::max(m_ambientIntensity, 0.0f)},
              .shadowViewProjection = m_shadowData.viewProjection,
              .shadowParameters = {m_shadows ? 1.f : 0.f, m_depthBias,
                                   m_normalBias * m_worldTexelSize, 0.f}};
  }

private:
  imvk::utils::GLTFModel::Bounds m_bounds;
  glm::vec3 m_direction{-0.4f, -1.0f, -0.25f};
  glm::vec3 m_color{1.0f, 0.95f, 0.85f};
  float m_intensity = 5.0f;
  glm::vec3 m_ambientColor{0.55f, 0.65f, 1.0f};
  float m_ambientIntensity = 0.25f;
  bool m_shadows = true;
  float m_depthBias = .0005f;
  float m_normalBias = 1.f;
  glm::vec3 m_shadowDirection{0.f};
  float m_worldTexelSize = 0.f;
  Uniform m_data;
  FirstPersonCamera::Uniform m_shadowData;
  UniformBuffer<Uniform, imvk::fon_type::swap_mut> m_uniform;
  UniformBuffer<FirstPersonCamera::Uniform, imvk::fon_type::swap_mut>
      m_shadowUniform;
  imvk::StageSet<imvk::utils::ProjectionStage> m_projection;
};

static_assert(sizeof(DirectionalLight::Uniform) == sizeof(float) * 32);

class ExampleEnvironment : public imvk::utils::RuntimeEnvironment {
public:
  ExampleEnvironment(imvk::GraphicsEngine &engine, imvk::utils::Window &window,
                     std::string_view scene)
      : imvk::utils::RuntimeEnvironment(engine, window), m_model(scene),
        m_mat_model(m_model.materialize(engine, copyEngine(), shaderLoader())),
        m_camera(engine, window, shaderLoader()),
        m_light(engine, shaderLoader(), m_mat_model.bounds()) {}

  const auto &model() { return m_mat_model; }
  auto &camera() { return m_camera; }
  auto &light() { return m_light; }
  void onGui() const override { m_light.onGui(); }

private:
  imvk::utils::GLTFModel m_model;
  imvk::utils::GLTFModel::Materialized m_mat_model;
  FirstPersonCamera m_camera;
  mutable DirectionalLight m_light;
};

class ShadowScene final : public imvk::graph::MatScene {
public:
  ShadowScene(ExampleEnvironment &env,
              const imvk::graph::Scene::RuntimeInfo &info)
      : m_env(env),
        m_lighting(imvk::StageSetBuilder{
            env.engine(), imvk::StageLayout<imvk::utils::LightingStage>(
                              env.engine(), env.shaderLoader(), "shadow",
                              info.renderingInfo)}),
        m_geometry(imvk::StageSetBuilder{
            env.engine(), imvk::StageLayout<imvk::utils::GeometryStage>(
                              env.engine(), env.shaderLoader(), "workshop")}),
        m_material(imvk::StageSetBuilder{
            env.engine(),
            imvk::StageLayout<imvk::utils::MaterialStage>(
                env.engine(), env.shaderLoader(), "shadow",
                vkw::RasterizationStateCreateInfo{},
                vkw::DepthTestStateCreateInfo{VK_COMPARE_OP_LESS, true})}) {}

  static imvk::graph::Scene get() {
    imvk::graph::Scene scene;
    scene.attachments.push_back(imvk::ir::depthAttachment());
    scene.attachments.back().store = imvk::ir::StoreOp::store;
    scene.materialize = [](const auto &envBase, const auto &info) {
      auto &env = const_cast<ExampleEnvironment &>(
          dynamic_cast<const ExampleEnvironment &>(envBase));
      return std::make_unique<ShadowScene>(env, info);
    };
    return scene;
  }
  void onDraw(vkw::RenderPassRecorder &commands,
              const imvk::Frame &frame) override {
    imvk::utils::PipelineManager model{m_env.pipelinePool(), commands, frame};
    m_env.model().drawShadow(model, commands, frame, m_env.light().projection(),
                             m_lighting);
    imvk::utils::PipelineManager display{m_env.pipelinePool(), commands, frame};
    display.bind(m_geometry, m_env.light().projection(), m_material,
                 m_lighting);
    display.bindPipeline();
    commands.draw(6, 1);
  }

private:
  ExampleEnvironment &m_env;
  imvk::StageSet<imvk::utils::LightingStage> m_lighting;
  imvk::StageSet<imvk::utils::GeometryStage> m_geometry;
  imvk::StageSet<imvk::utils::MaterialStage> m_material;
};

class MainScene : public imvk::graph::MatScene {
public:
  MainScene(ExampleEnvironment &env,
            const imvk::graph::Scene::RuntimeInfo &sceneInfo)
      : m_env(env),
        m_gui(env.window(), env.engine(), env.copyEngine(), env.shaderLoader()),
        m_displayGeometry(imvk::StageSetBuilder{
            env.engine(), imvk::StageLayout<imvk::utils::GeometryStage>(
                              env.engine(), env.shaderLoader(), "workshop")}),
        m_displayMaterial([&] {
          auto layout = imvk::StageLayout<imvk::utils::MaterialStage>(
              env.engine(), env.shaderLoader(), "workshop",
              vkw::RasterizationStateCreateInfo{},
              vkw::DepthTestStateCreateInfo{VK_COMPARE_OP_LESS, true});
          auto builder = imvk::StageSetBuilder{env.engine(), layout};
          builder.addDescriptorSet(3).addDescriptor(
              sceneInfo.descriptors.front().descriptor, 0);
          return builder;
        }()),
        m_lighting([&] {
          auto layout = imvk::StageLayout<imvk::utils::LightingStage>(
              env.engine(), env.shaderLoader(), "directional_pbr_hdr",
              sceneInfo.renderingInfo);
          auto builder = imvk::StageSetBuilder{env.engine(), layout};
          builder.addDescriptorSet(4)
              .addDescriptor(env.light().uniform(), 0)
              .addDescriptor(sceneInfo.descriptors[1].descriptor, 1);
          return builder;
        }()) {
    assert(sceneInfo.descriptors.size() == 2);
    m_gui.updateRenderingInfo(sceneInfo.renderingInfo,
                              sceneInfo.framebufferInfo,
                              imvk::utils::GUI::InputMode::window);
  }
  static imvk::graph::Scene get() {
    imvk::graph::Scene ret{};

    ret.attachments.push_back(
        imvk::ir::colorAttachment(imvk::ir::LoadOp::clear));
    ret.attachments.push_back(
        imvk::ir::depthAttachment(imvk::ir::LoadOp::clear));
    ret.attachments.back().store = imvk::ir::StoreOp::store;
    ret.attachments.push_back(
        imvk::ir::colorAttachment(imvk::ir::LoadOp::clear));
    ret.attachments.front().clear = {.012f, .018f, .035f, 1.f};
    ret.descriptors.emplace_back(imvk::ir::sampledImage());
    ret.descriptors.emplace_back(
        imvk::ir::sampledImage(VK_SHADER_STAGE_FRAGMENT_BIT));
    ret.materialize = [](const imvk::graph::RuntimeEnvironment &envBase,
                         const imvk::graph::Scene::RuntimeInfo &sceneInfo) {
      assert(dynamic_cast<const imvk::utils::RuntimeEnvironment *>(&envBase));
      auto *env = dynamic_cast<const ExampleEnvironment *>(&envBase);
      if (!env)
        throw std::runtime_error("Incorrect runtime environment");
      auto &mutEnv = const_cast<ExampleEnvironment &>(*env);
      return std::make_unique<MainScene>(mutEnv, sceneInfo);
    };
    return ret;
  }
  void onDraw(vkw::RenderPassRecorder &commands,
              const imvk::Frame &frame) override {
    // Keep window input active in the F1 view; UI is composited by the editor
    // after HDR processing, outside this multiple-attachment render pass.
    m_gui.gui([] {});
    m_env.camera().update();
    imvk::utils::PipelineManager mng{m_env.pipelinePool(), commands, frame};
    m_env.model().draw(mng, commands, frame, m_env.camera().projection(),
                       m_lighting);

    // Each independent pipeline sequence owns its descriptor binding cache.
    imvk::utils::PipelineManager display{m_env.pipelinePool(), commands, frame};
    display.bind(m_displayGeometry, m_env.camera().projection(),
                 m_displayMaterial, m_lighting);
    display.bindPipeline();
    commands.draw(6, 1);
  }

private:
  ExampleEnvironment &m_env;
  imvk::utils::GUI m_gui;
  imvk::StageSet<imvk::utils::GeometryStage> m_displayGeometry;
  imvk::StageSet<imvk::utils::MaterialStage> m_displayMaterial;
  imvk::StageSet<imvk::utils::LightingStage> m_lighting;
};

int app(std::string_view scene, unsigned smokeFrames, bool smokeEditor) try {
  AllocLogger allocLogger{};
  // Open vulkan loader library, construct vulkan instance, pick
  // physical device and construct logical device.
  imvk::utils::Device imvkDevice{
      imvk::utils::DeviceCreateInfo{.enableValidation = false}};

  // Create presentable window and it's surface. This will be used as
  // swapchain factory.
  imvk::utils::WindowSettings windowSettings{
      .title = "Graph Editor", .width = 1400, .height = 900};
  imvk::utils::Window window{windowSettings, imvkDevice.get().parent()};

  // Create instance of imvk context.
  imvk::ContextCreateInfo imvkCCI{};

  imvk::Context imvkContext{imvkDevice.get(), imvkDevice.getAllocator(),
                            imvkCCI};

  // Create graphics engine.
  imvk::GraphicsEngineCreateInfo eCi{.swapchainFactory = &window,
                                     .maxFramesInFlight = 2};
  auto graphicsEngine = imvk::GraphicsEngine(imvkContext, eCi);

  auto offscreenScene = OffscreenScene::get();
  auto mainScene = MainScene::get();
  auto shadowScene = ShadowScene::get();
  auto channelShuffle = ChannelShuffleComputeContext::get();

  mlir::MLIRContext graphCtx;
  auto workloads = imvk::utils::workshopWorkloads();
  auto iniWf = imvk::utils::workshopModule(graphCtx, mainScene, offscreenScene,
                                           shadowScene, workloads);

  ExampleEnvironment matEnv{graphicsEngine, window, scene};
  imvk::utils::GraphEditor::SceneTable availableScenes{
      {"Main", std::cref(mainScene)},
      {"Offscreen", std::cref(offscreenScene)},
      {"Shadow", std::cref(shadowScene)}};
  imvk::utils::GraphEditor::ComputeContextTable availableComputeContexts{
      {"channel_shuffle", std::cref(channelShuffle)}};
  imvk::utils::GraphEditor ged{
      matEnv, std::move(iniWf), std::move(availableScenes),
      std::move(availableComputeContexts), std::move(workloads)};

  boost::scope::scope_fail flushOnFailure{[&] { graphicsEngine.flush(); }};
  //  Main application loop.
  unsigned renderedFrames = 0;
  unsigned editStep = 0;
  bool resizeRequested = false;
  bool resizeObserved = false;
  VkExtent3D resizeFrom{};
  while (!window.shouldClose() &&
         (smokeFrames == 0 || renderedFrames < smokeFrames)) {
    window.pollEvents();
    if (smokeEditor) {
      // Exercise projection reconstruction and the shader's visibility bypass
      // in the existing validation lane, including the vertical-light case.
      if (renderedFrames == 4)
        matEnv.light().setDirection({0.f, -1.f, 0.f});
      else if (renderedFrames == 5)
        matEnv.light().setDirection({0.f, 0.f, 0.f});
      else if (renderedFrames == 6)
        matEnv.light().setDirection({-.4f, -1.f, -.25f});
      matEnv.light().setShadows(renderedFrames != 7);
    }
    matEnv.light().update();
    if (window.clock().totalFrames() % 10000 == 0u) {
      allocLogger.stamp(10000);
    }
    bool recorded = false;
    if (smokeEditor && !resizeRequested && renderedFrames >= 10) {
      resizeFrom =
          graphicsEngine.swapchain().get().images().front().fullInfo().extent;
      int width, height;
      glfwGetWindowSize(window.rawHandle(), &width, &height);
      glfwSetWindowSize(window.rawHandle(), width + 64, height + 32);
      window.pollEvents();
      resizeRequested = true;
    }
    if (smokeEditor && editStep < 14 && renderedFrames >= 2 + editStep * 2)
      ged.requestValidationEdit(editStep++);
    try {
      graphicsEngine.submitFrame([&](const imvk::Frame &frame) {
        auto tail = ged.execute(frame);
        recorded = true;
        return tail;
      });
    } catch (const imvk::utils::GraphEditor::RecordingCancelled &) {
      // Keep the previous runtime for the next frame. Already accepted batches
      // remain owned; only the unsubmitted tail is discarded during recovery.
    }
    if (recorded) {
      if (resizeRequested) {
        const auto extent =
            graphicsEngine.swapchain().get().images().front().fullInfo().extent;
        resizeObserved |= extent.width != resizeFrom.width ||
                          extent.height != resizeFrom.height;
      }
      ++renderedFrames;
    }
  }
  graphicsEngine.flush();
  if (smokeEditor)
    ged.requestValidationEdit(14);
  if (smokeFrames && renderedFrames != smokeFrames)
    throw std::runtime_error("Window closed before smoke frames completed");
  if (smokeFrames)
    std::cout << "Rendered " << renderedFrames << " smoke frames\n";
  if (smokeEditor && editStep != 14)
    throw std::runtime_error("editor smoke did not complete all edits");
  if (smokeEditor && !resizeObserved)
    throw std::runtime_error(
        "editor smoke did not recreate the resized swapchain");
  if (smokeEditor)
    std::cout << "Swapchain resize acceptance passed\n";
  if (smokeEditor)
    std::cout << "MLIR editor acceptance passed\n";

  return 0;
} catch (std::runtime_error &e) {
  std::cerr << "RUNTIME ERROR: " << e.what() << std::endl;
  return 1;
} catch (std::logic_error &e) {
  std::cerr << "LOGIC ERROR: " << e.what() << std::endl;
  return 1;
} catch (...) {
  std::cerr << "UNKNOWN ERROR" << std::endl;
  return 1;
}

int main(int argc, char **argv) try {
  bool assetsOnly = false;
  unsigned smokeFrames = 0;
  bool smokeEditor = false;
  std::string scene = "Default";
  for (int i = 1; i < argc; ++i) {
    const std::string_view argument = argv[i];
    if (argument == "--check-assets") {
      assetsOnly = true;
    } else if (argument == "--smoke-editor") {
      smokeEditor = true;
    } else if (argument == "--scene" && i + 1 < argc) {
      scene = argv[++i];
    } else if (argument == "--smoke-frames" && i + 1 < argc) {
      const std::string_view count = argv[++i];
      const auto result = std::from_chars(
          count.data(), count.data() + count.size(), smokeFrames);
      if (result.ec != std::errc{} ||
          result.ptr != count.data() + count.size() || smokeFrames == 0 ||
          smokeFrames > 10000)
        throw std::runtime_error(
            "--smoke-frames requires a count from 1 to 10000");
    } else if (argument == "--help") {
      std::cout
          << "Usage: graph_editor [--check-assets] [--smoke-frames N] "
             "[--smoke-editor] "
             "[--scene NAME|FILE.gltf|FILE.glb]\n"
             "IMVK_ASSET_ROOT overrides the installed share/imvk directory.\n"
             "--check-assets checks data without a Vulkan device or display.\n"
             "Rendering requires a Vulkan 1.3 driver and a GLFW display.\n";
      return 0;
    } else {
      throw std::runtime_error("Unknown or incomplete argument: " +
                               std::string{argument});
    }
  }
  if (smokeEditor) {
    if (smokeFrames < 30)
      throw std::runtime_error(
          "--smoke-editor requires --smoke-frames 30 or more");
  }
  imvk::utils::checkAssets();
  if (assetsOnly) {
    imvk::utils::GLTFModel model{scene};
    std::cout << "Parsed scene: " << imvk::utils::scenePath(scene) << '\n';
    return 0;
  }
  int ret = 0;

  ret = app(scene, smokeFrames, smokeEditor);
  std::cout << "Total allocations: "
            << totalAllocations.load(std::memory_order_acquire) << std::endl;
  std::cout << "Total frees: " << totalFrees.load(std::memory_order_acquire)
            << std::endl;
  std::cout << "Total bytes allocated: "
            << totalAllocated.load(std::memory_order_acquire) << std::endl;

  return ret;
} catch (const std::exception &error) {
  std::cerr << "graph_editor: " << error.what() << '\n';
  return 1;
}
