// Parse GoogleTest before Vulkan's platform headers introduce X11 macros.
#include <gtest/gtest.h>

#include "GraphLayout.hpp"
#include "IMVKGraphEditorUI.hpp"
#include "Shadow.hpp"
#include "Workshop.hpp"
#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/Support/Debug.hpp"
#include "imvk/graph/Support/Draft.hpp"
#include "imvk/graph/Transforms/Execution.hpp"
#include "imvk/graph/Transforms/Storage.hpp"
#include <algorithm>
#include <boost/scope/scope_exit.hpp>

namespace imvk::utils {
namespace {
struct Workshop : testing::Test {
  mlir::MLIRContext context;
  graph::Scene scene, offscreen, shadow;
  EditorWorkloads workloads = workshopWorkloads();
  Workshop() {
    scene.attachments = {ir::colorAttachment(), ir::depthAttachment(),
                         ir::colorAttachment()};
    scene.attachments[1].store = ir::StoreOp::store;
    scene.descriptors.push_back(ir::sampledImage());
    scene.descriptors.push_back(ir::sampledImage(VK_SHADER_STAGE_FRAGMENT_BIT));
    offscreen.attachments.push_back(ir::colorAttachment());
    shadow.attachments.push_back(ir::depthAttachment());
    shadow.attachments.back().store = ir::StoreOp::store;
  }
  auto module() {
    return workshopModule(context, scene, offscreen, shadow, workloads);
  }
};
TEST_F(Workshop, DefaultCompilesWithReadbackContinuationAndNamedOutputs) {
  auto source = module();
  auto compiled = graph::compile(*source);
  ASSERT_TRUE(mlir::succeeded(compiled));
  auto entry = compiled->module().lookupSymbol<mlir::func::FuncOp>("frame");
  EXPECT_EQ(entry.getNumResults(), 7u);
  EXPECT_EQ(entry.getResultAttrOfType<mlir::StringAttr>(0, "imvk.export_name")
                .getValue(),
            "color");
  EXPECT_EQ(entry.getResultAttrOfType<mlir::StringAttr>(1, "imvk.export_name")
                .getValue(),
            "texture");
  auto plan = ir::readExecutionPlan(entry);
  ASSERT_TRUE(mlir::succeeded(plan));
  EXPECT_TRUE(llvm::any_of(
      *plan, [](const auto &step) { return !step.waits.empty(); }));
}
TEST_F(Workshop, CompatibleEffectSelectionsCompile) {
  for (auto replacement :
       {"compute.invert", "compute.posterize", "compute.comparison"}) {
    auto source = module();
    source->walk([&](ir::ComputePassOp call) {
      if (call.getCallee() ==
          (llvm::StringRef(replacement) == "compute.comparison"
               ? "compute.composite"
               : "compute.shuffle"))
        call.setCallee(replacement);
    });
    EXPECT_TRUE(mlir::succeeded(graph::compile(*source))) << replacement;
  }
}
TEST_F(Workshop, BloomReusesDownsampleStorageWithoutPreservationCopies) {
  ir::GraphBuilder graph(context);
  graph::Scene clear;
  clear.attachments.push_back(ir::colorAttachment());
  auto declaration =
      graph.declareWorkload("test.hdr", graph::sceneContract(clear));
  ASSERT_TRUE(mlir::succeeded(declaration));
  auto input = graph.makeImage(graph.extent({65, 33, 1}),
                               graph.format(VK_FORMAT_R32G32B32A32_SFLOAT));
  auto cleared = graph.call(*declaration, input);
  ASSERT_TRUE(mlir::succeeded(cleared));
  auto hdr = cleared->front();
  auto bloom = workshopBloom(graph, hdr, workloads);
  ASSERT_TRUE(
      mlir::succeeded(graph.setOutputs({{"hdr", hdr}, {"bloom", bloom}})));
  auto compiled = graph::compile(graph.module());
  ASSERT_TRUE(mlir::succeeded(compiled));
  auto entry = compiled->module().lookupSymbol<mlir::func::FuncOp>("frame");
  auto resources = ir::readResourcePlan(entry);
  ASSERT_TRUE(mlir::succeeded(resources));
  // Original HDR + four downsample images + a full-resolution bloom resolve.
  EXPECT_EQ(resources->size(), 6u);
  llvm::SmallVector<ir::ComputePassOp> down, up;
  unsigned copies = 0;
  entry.walk([&](ir::CopyImageOp) { ++copies; });
  entry.walk([&](ir::ComputePassOp pass) {
    if (pass.getCallee() == "compute.bloom_upsample")
      up.push_back(pass);
    else
      down.push_back(pass);
  });
  ASSERT_EQ(down.size(), 4u);
  ASSERT_EQ(up.size(), 4u);
  for (unsigned i = 0; i < 3; ++i) {
    auto original = ir::storageId(down[2 - i]->getResult(0));
    auto updated = ir::storageId(up[i]->getResult(0));
    ASSERT_TRUE(mlir::succeeded(original));
    ASSERT_TRUE(mlir::succeeded(updated));
    EXPECT_EQ(*original, *updated);
  }
  EXPECT_EQ(copies, 0u);
}
TEST_F(Workshop, ShadowDepthFeedsMainLightingAndPreview) {
  auto source = module();
  ir::RenderPassOp shadowPass, mainPass;
  source->walk([&](ir::RenderPassOp pass) {
    if (pass.getCallee() == "scene.Shadow")
      shadowPass = pass;
    if (pass.getCallee() == "scene.Main")
      mainPass = pass;
  });
  ASSERT_TRUE(shadowPass && mainPass);
  ASSERT_EQ(shadowPass->getNumResults(), 1u);
  ASSERT_EQ(mainPass->getNumOperands(), 5u);
  EXPECT_EQ(mainPass->getOperand(4), shadowPass->getResult(0));
  EXPECT_TRUE(mlir::succeeded(graph::compile(*source)));
}

TEST(ShadowCamera, FitsEveryWorldCornerIncludingVerticalAndZeroDirections) {
  const glm::vec3 minimum(-10.f, -.55f, -8.f), maximum(10.f, 5.1f, 8.f);
  for (auto direction :
       {glm::vec3(-.4f, -1.f, -.25f), glm::vec3(0, -1, 0), glm::vec3(0, 1, 0),
        glm::vec3(1, 0, 0), glm::vec3(0)}) {
    auto camera = directionalShadowCamera(minimum, maximum, direction);
    EXPECT_GT(camera.worldTexelSize, 0.f);
    for (unsigned i = 0; i < 8; ++i) {
      glm::vec4 corner(i & 1 ? maximum.x : minimum.x,
                       i & 2 ? maximum.y : minimum.y,
                       i & 4 ? maximum.z : minimum.z, 1.f);
      auto clip = camera.viewProjection * corner;
      for (unsigned axis = 0; axis < 3; ++axis) {
        EXPECT_TRUE(std::isfinite(clip[axis]));
        EXPECT_GT(clip[axis] / clip.w, axis == 2 ? 0.f : -1.f);
        EXPECT_LT(clip[axis] / clip.w, 1.f);
      }
    }
  }
}

TEST(ShadowCamera, FitsTranslatedDegenerateBoundsAndOrdersDepthAlongLightRays) {
  const glm::vec3 center(400, -200, 50),
      direction = glm::normalize(glm::vec3(-.4f, -1, -.25f));
  auto camera = directionalShadowCamera(center, center, direction);
  auto clip = camera.viewProjection * glm::vec4(center, 1);
  EXPECT_NEAR(clip.x, 0.f, .001f);
  EXPECT_NEAR(clip.y, 0.f, .001f);
  EXPECT_GT(clip.z, 0.f);
  EXPECT_LT(clip.z, 1.f);
  auto ahead = camera.viewProjection * glm::vec4(center + direction * .01f, 1);
  EXPECT_GT(ahead.z, clip.z);
}
TEST_F(Workshop, DraftSupportsExposureBypassAndFullResolutionEffects) {
  auto source = module();
  ir::editor::GraphDraft draft(*source);
  std::optional<ir::editor::DraftPin> manual, screen;
  for (const auto &node : draft.nodes()) {
    if (node.is<ir::ScreenExtentOp>())
      screen = {node.id, 0};
    if (auto label = mlir::dyn_cast_or_null<mlir::StringAttr>(
            node.attributes.get("imvk.editor_label"));
        label && label.getValue().starts_with("Manual exposure"))
      manual = {node.id, 0};
  }
  ASSERT_TRUE(manual && screen);
  for (const auto &node : draft.nodes()) {
    if (node.is<ir::HalfExtentOp>()) {
      // Reconnect consumers to the original screen extent.
      for (const auto &consumer : draft.nodes())
        for (unsigned i = 0; i < consumer.inputs.size(); ++i)
          if (consumer.inputs[i] && consumer.inputs[i]->node == node.id)
            ASSERT_TRUE(draft.connect(consumer.id, i, *screen));
    }
    if (auto callee = mlir::dyn_cast_or_null<mlir::FlatSymbolRefAttr>(
            node.attributes.get("callee"));
        callee && callee.getValue() == "compute.composite")
      ASSERT_TRUE(draft.connect(node.id, 4, *manual));
  }
  auto edited = draft.commit();
  ASSERT_TRUE(mlir::succeeded(edited));
  EXPECT_TRUE(mlir::succeeded(graph::compile(**edited)));
}
TEST_F(Workshop, SourceAndCompiledLayoutsAreCompactAndDisjoint) {
  auto source = module();
  auto check = [](const std::vector<LayoutNode> &nodes,
                  const std::vector<LayoutEdge> &edges) {
    auto positions = compactGraphLayout(nodes, edges);
    std::vector<size_t> ranks(nodes.size());
    for (size_t pass = 0; pass < nodes.size(); ++pass)
      for (auto edge : edges)
        ranks[edge.consumer] =
            std::max(ranks[edge.consumer], ranks[edge.producer] + 1);
    float width = 0, height = 0;
    for (size_t i = 0; i < nodes.size(); ++i) {
      width = std::max(width, positions[i].x + nodes[i].width);
      height = std::max(height, positions[i].y + nodes[i].height);
      for (size_t j = 0; j < i; ++j)
        EXPECT_TRUE(positions[i].x + nodes[i].width <= positions[j].x ||
                    positions[j].x + nodes[j].width <= positions[i].x ||
                    positions[i].y + nodes[i].height <= positions[j].y ||
                    positions[j].y + nodes[j].height <= positions[i].y);
    }
    EXPECT_LT(width,
              (*std::max_element(ranks.begin(), ranks.end()) + 1) * 420 * .8);
    EXPECT_GT(width / height, .5)
        << "nodes=" << nodes.size() << ", bounds=" << width << " x " << height;
    EXPECT_LT(width / height, 3.5);
    EXPECT_EQ(positions, compactGraphLayout(nodes, edges));
  };
  ir::editor::GraphDraft draft(*source);
  std::vector<LayoutNode> nodes;
  std::vector<LayoutEdge> edges;
  std::map<uint64_t, size_t> indices;
  for (const auto &node : draft.nodes()) {
    indices.emplace(node.id, nodes.size());
    nodes.push_back(
        {node.id, 370,
         float(90 + 22 * std::max(node.inputs.size(), node.resultTypes.size())),
         isLayoutAuxiliary(node.operation)});
  }
  for (const auto &node : draft.nodes())
    for (auto input : node.inputs)
      if (input)
        edges.push_back({indices.at(input->node), indices.at(node.id)});
  check(nodes, edges);
  auto compiled = graph::compile(*source);
  ASSERT_TRUE(mlir::succeeded(compiled));
  auto debug = graph::debug::inspect(compiled->module());
  nodes.clear();
  edges.clear();
  for (size_t i = 0; i < debug.nodes.size(); ++i) {
    const auto &node = debug.nodes[i];
    nodes.push_back(
        {i + 1, 450,
         float(110 + 22 * std::max(node.inputs.size(), node.outputs.size())),
         isLayoutAuxiliary(node.operation)});
  }
  for (auto edge : debug.edges)
    edges.push_back({edge.producer, edge.consumer});
  check(nodes, edges);
}
TEST_F(Workshop, ActualSourceCanvasUsesDisjointMeasuredNodeBounds) {
  auto source = module();
  ir::editor::GraphDraft draft(*source);
  GraphEditorUI::Choices choices;
  for (const auto &[name, record] : workloads)
    choices.emplace(name, record.contract);
  auto *imgui = ImGui::CreateContext();
  boost::scope::scope_exit destroyContext{
      [&] { ImGui::DestroyContext(imgui); }};
  auto &io = ImGui::GetIO();
  io.IniFilename = io.LogFilename = nullptr;
  io.DisplaySize = {1600, 1000};
  io.DeltaTime = 1.F / 60;
  unsigned char *pixels;
  int width, height;
  io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
  io.Fonts->SetTexID(1);
  ax::NodeEditor::Config config;
  config.SettingsFile = nullptr;
  auto *editor = ax::NodeEditor::CreateEditor(&config);
  boost::scope::scope_exit destroyEditor{[&] {
    ax::NodeEditor::SetCurrentEditor(nullptr);
    ax::NodeEditor::DestroyEditor(editor);
  }};
  GraphEditorUI ui(draft, choices);
  for (unsigned frame = 0; frame < 6; ++frame) {
    ImGui::NewFrame();
    ImGui::SetNextWindowPos({0, 0});
    ImGui::SetNextWindowSize(io.DisplaySize);
    ImGui::Begin("Workshop layout");
    ax::NodeEditor::SetCurrentEditor(editor);
    ax::NodeEditor::Begin("Source");
    EXPECT_FALSE(ui.draw());
    ax::NodeEditor::End();
    ui.drawTooltips();
    ImGui::End();
    ImGui::Render();
  }
  std::vector<ax::NodeEditor::NodeId> ids(ax::NodeEditor::GetNodeCount());
  ASSERT_EQ(ax::NodeEditor::GetOrderedNodeIds(ids.data(), int(ids.size())),
            ids.size());
  ASSERT_EQ(ids.size(), draft.nodes().size());
  for (size_t i = 0; i < ids.size(); ++i) {
    auto a = ax::NodeEditor::GetNodePosition(ids[i]);
    auto aa = ax::NodeEditor::GetNodeSize(ids[i]);
    for (size_t j = 0; j < i; ++j) {
      auto b = ax::NodeEditor::GetNodePosition(ids[j]);
      auto bb = ax::NodeEditor::GetNodeSize(ids[j]);
      EXPECT_TRUE(a.x + aa.x <= b.x || b.x + bb.x <= a.x || a.y + aa.y <= b.y ||
                  b.y + bb.y <= a.y);
    }
  }
}
} // namespace
} // namespace imvk::utils
