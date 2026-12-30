#define IMGUI_DEFINE_MATH_OPERATORS
#include "IMVKGraphDebugUI.hpp"
#include "IMVKGraphEditorUI.hpp"
#include "IMVKGraphSource.hpp"
#include "imvk/graph/Compilation.hpp"
#include "imvk/graph/IR/Builders.hpp"
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <gtest/gtest.h>
#include <imgui_internal.h>
#include <imgui_node_editor_internal.h>
#include <iostream>
#include <limits>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/Diagnostics.h>
#include <vulkan/vulkan_core.h>

namespace ed = ax::NodeEditor;
namespace detail = ax::NodeEditor::Detail;
namespace imvk::utils {
// Only the test translation unit depends on pinned UI internals. All drawing,
// ID allocation, popup placement and gesture handling is production code.
class GraphEditorUITestAccess {
public:
  static ed::NodeId node(GraphEditorUI &ui, uint64_t id) {
    return ui.nodeID(id);
  }
  static ed::PinId pin(GraphEditorUI &ui, uint64_t id, bool out,
                       unsigned i = 0) {
    return ed::PinId(ui.pin(id, out, i));
  }
  static ed::LinkId link(GraphEditorUI &ui, uint64_t id, unsigned i = 0) {
    return ed::LinkId(ui.link(id, i));
  }
  static void position(GraphEditorUI &ui, uint64_t id, ImVec2 pos) {
    ed::SetNodePosition(ui.nodeID(id), pos);
    ui.positioned.insert(id);
    ui.navigate = false;
  }
  static ImRect trigger(GraphEditorUI &ui, uint64_t id) {
    auto &popup = ui.popups.at(id);
    return {ed::CanvasToScreen(popup.min), ed::CanvasToScreen(popup.max)};
  }
  static bool connected(GraphEditorUI &ui, uint64_t id, unsigned i = 0) {
    return ui.connected(id, i);
  }
  static std::string label(GraphEditorUI &ui, uint64_t id, bool output,
                           unsigned i = 0) {
    return ui.pinLabel(*ui.draft.find(id), output, i);
  }
  static std::set<uintptr_t> handles(GraphEditorUI &ui) {
    std::set<uintptr_t> result;
    for (const auto &[id, handle] : ui.nodes)
      EXPECT_TRUE(result.insert(handle).second);
    for (const auto &[key, handle] : ui.pins)
      EXPECT_TRUE(result.insert(handle).second);
    for (const auto &[key, handle] : ui.linkIDs)
      EXPECT_TRUE(result.insert(handle).second);
    EXPECT_FALSE(result.contains(0));
    return result;
  }
  static void overflow(GraphEditorUI &ui) {
    ui.nextID = (std::numeric_limits<uintptr_t>::max)();
    EXPECT_EQ(ui.allocate(), (std::numeric_limits<uintptr_t>::max)());
    EXPECT_THROW(ui.allocate(), std::overflow_error);
  }
  static bool pinError(GraphEditorUI &ui, uint64_t id, bool output,
                       unsigned index) {
    return ui.pinError(id, output, index);
  }
};
class GraphDebugUITestAccess {
public:
  static auto compiledAlgorithm(const GraphDebugUI &ui) {
    return ui.compiledLayout;
  }
  static void compiledTab(GraphDebugUI &ui) { ui.requestGraphTab = 1; }
  static void graphTab(GraphDebugUI &ui, int tab) { ui.requestGraphTab = tab; }
  static void runtimeTab(GraphDebugUI &ui) { ui.requestDiagnostics = false; }
  static size_t history(GraphDebugUI &ui) { return ui.history.size(); }
  static auto &compiled(GraphDebugUI &ui) { return ui.compiled; }
  static auto &diagnostics(GraphDebugUI &ui) { return ui.diagnostics; }
  static auto selection(GraphDebugUI &ui) { return ui.selectedSource; }
  static void select(GraphDebugUI &ui, size_t index) {
    ui.selectDiagnostic(index);
  }
  static auto *editor(GraphDebugUI &ui) { return ui.compiledEditor; }
  static ed::NodeId node(GraphDebugUI &ui, size_t index) {
    return ui.handles.at(index).node;
  }
  static ed::PinId pin(GraphDebugUI &ui, size_t index, bool output,
                       size_t pin) {
    const auto &handles = ui.handles.at(index);
    return (output ? handles.outputs : handles.inputs).at(pin);
  }
  static void position(GraphDebugUI &ui, size_t index, ImVec2 position) {
    ed::SetCurrentEditor(ui.compiledEditor);
    ed::SetNodePosition(ui.handles.at(index).node, position);
    ui.layoutCompiled = false;
  }
  static void ratios(GraphDebugUI &ui, float source, float bottom) {
    ui.sourceRatio = source;
    ui.bottomRatio = bottom;
  }
};
namespace {
using Access = GraphEditorUITestAccess;
using ir::editor::EditorID;
class GraphEditorUIFrame : public testing::Test {
protected:
  mlir::MLIRContext context;
  ir::GraphBuilder source{context};
  GraphEditorUI::Choices choices;
  std::unique_ptr<ir::editor::GraphDraft> draft;
  std::unique_ptr<GraphEditorUI> ui;
  std::unique_ptr<GraphDebugUI> workspace;
  ImGuiContext *imgui = nullptr;
  ed::EditorContext *editor = nullptr;
  ImVec2 size{1400, 900}, offset{0, 0};
  bool useHost = true, lastEdited = false, auxiliary = false;
  bool captureText = false;
  bool workspaceToolbar = false, previewControlsDrawn = false,
       previewFilter = false;
  ImVec2 footerEnd{};
  ImRect previewControlRect;
  std::string renderedText;
  unsigned edits = 0;
  void SetUp() override {
    auto extent = source.extent({16, 8, 1});
    auto format = source.format(44);
    source.format(37);
    source.integer(2);
    source.integer(3);
    auto image = source.makeImage(extent, format);
    source.imageExtent(image);
    source.cloneImage(image);
    ASSERT_TRUE(mlir::succeeded(source.setOutputs({{"color", image, true}})));
    ir::WorkloadContract contract{
        ir::WorkloadKind::host, {ir::HostValueKind::format}, {}, {}};
    choices.emplace("host.alpha", contract);
    choices.emplace("host.beta", contract);
    choices.emplace("host.incompatible", ir::WorkloadContract{});
    for (auto &[name, value] : choices) {
      if (name == "host.alpha") {
        auto external = source.declareWorkload(name, value);
        ASSERT_TRUE(mlir::succeeded(external));
        ASSERT_TRUE(mlir::succeeded(source.call(*external)));
      }
    }
    draft = std::make_unique<ir::editor::GraphDraft>(source.module());
    ui = std::make_unique<GraphEditorUI>(*draft, choices);
    initImGui();
    ed::Config config;
    config.SettingsFile = nullptr;
    editor = ed::CreateEditor(&config);
    ed::SetCurrentEditor(editor);
    for (const auto &node : draft->nodes())
      Access::position(*ui, node.id, ImVec2(-4000, -4000));
    frame();
    frame();
  }
  void initImGui() {
    imgui = ImGui::CreateContext();
    auto &io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.LogFilename = nullptr;
    io.DeltaTime = 1.0F / 60;
    io.ConfigInputTrickleEventQueue = false;
    io.ConfigDebugHighlightIdConflicts = true;
    unsigned char *pixels;
    int w, h;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
    io.Fonts->SetTexID(1);
    GImGui->ErrorCallback = [](ImGuiContext *, void *, const char *message) {
      ADD_FAILURE() << "ImGui API error: " << message;
    };
  }
  void TearDown() override {
    workspace.reset();
    ed::DestroyEditor(editor);
    ed::SetCurrentEditor(nullptr);
    ImGui::DestroyContext(imgui);
  }
  detail::EditorContext &internal() {
    return *reinterpret_cast<detail::EditorContext *>(editor);
  }
  EditorID find(llvm::StringRef operation, unsigned occurrence = 0) {
    for (const auto &node : draft->nodes())
      if (node.operation == operation && occurrence-- == 0)
        return node.id;
    ADD_FAILURE() << "missing operation " << operation.str();
    return 0;
  }
  void frame() {
    auto &io = ImGui::GetIO();
    io.DisplaySize = size;
    ImGui::NewFrame();
    bool shown;
    if (useHost)
      shown = beginGraphEditorHost();
    else {
      ImGui::SetNextWindowPos(offset);
      ImGui::SetNextWindowSize(size - offset);
      shown = ImGui::Begin("Offset test host", nullptr,
                           ImGuiWindowFlags_NoSavedSettings);
    }
    if (shown) {
      ImGui::TextUnformatted("Toolbar");
      if (workspace) {
        if (captureText)
          ImGui::LogToBuffer();
        std::function<void()> toolbar;
        if (workspaceToolbar)
          toolbar = [&] {
            ImGui::Button("Recompile");
            footerEnd = ImGui::GetItemRectMax();
          };
        previewControlsDrawn = false;
        auto previewControls = [&] {
          previewControlsDrawn = true;
          ImGui::Checkbox("Linear filtering", &previewFilter);
          previewControlRect = {ImGui::GetItemRectMin(),
                                ImGui::GetItemRectMax()};
        };
        lastEdited =
            workspace->drawPanels(*ui, editor, {}, toolbar, previewControls);
        edits += lastEdited;
        if (captureText) {
          renderedText = GImGui->LogBuffer.c_str();
          ImGui::LogFinish();
        }
      } else {
        ed::SetCurrentEditor(editor);
        ed::Begin("MLIR graph", ImVec2(0, 0));
        if (captureText)
          ImGui::LogToBuffer();
        lastEdited = ui->draw();
        edits += lastEdited;
        ed::End();
        ui->drawTooltips();
        if (captureText) {
          renderedText = GImGui->LogBuffer.c_str();
          ImGui::LogFinish();
        }
      }
    }
    ImGui::End();
    if (auxiliary) {
      ImGui::SetNextWindowPos(ImVec2(30, 30));
      ImGui::SetNextWindowSize(ImVec2(200, 150));
      if (ImGui::Begin("Scene preview"))
        ImGui::Button("Preview control");
      ImGui::End();
    }
    // The conflict counter is accumulated during ItemHoverable, reset by the
    // NEXT NewFrame. The tooltip/count is latched one frame later.
    EXPECT_LE(GImGui->HoveredIdPreviousFrameItemCount, 1);
    EXPECT_LE(GImGui->DebugDrawIdConflictsCount, 1);
    EXPECT_EQ(GImGui->ErrorCountCurrentFrame, 0);
    ImGui::Render();
    EXPECT_EQ(GImGui->StyleVarStack.Size, 0);
    EXPECT_EQ(GImGui->CurrentWindowStack.Size, 0);
  }
  void settle(unsigned count = 4) {
    while (count--)
      frame();
  }
  void position(EditorID id, ImVec2 pos) {
    Access::position(*ui, id, pos);
    settle();
  }
  ImVec2 pinPoint(EditorID id, bool out, unsigned i = 0) {
    auto *pin = internal().FindPin(Access::pin(*ui, id, out, i));
    EXPECT_NE(pin, nullptr);
    auto point = pin->m_Pivot.GetCenter();
    point.x += out ? -3.0F : 3.0F; // ImRect.Max is exclusive.
    return internal().ToScreen(point);
  }
  ImVec2 body(EditorID id) {
    auto rect = internal().FindNode(Access::node(*ui, id))->m_Bounds;
    return internal().ToScreen(rect.Min + ImVec2(30, 12));
  }
  void hover(ImVec2 point) {
    ImGui::GetIO().AddMousePosEvent(point.x, point.y);
    settle();
  }
  void expectStableTooltipSwitch(ImVec2 point) {
    ImGui::GetIO().AddMousePosEvent(point.x, point.y);
    frame();
    auto tooltip = []() -> ImGuiWindow * {
      for (auto *window : GImGui->Windows)
        if (window->Active && !window->Hidden &&
            (window->Flags & ImGuiWindowFlags_Tooltip))
          return window;
      return nullptr;
    };
    auto *first = tooltip();
    ASSERT_NE(first, nullptr);
    auto firstSize = first->Size, firstPosition = first->Pos;
    auto contents = first->DC.CursorMaxPos - first->DC.CursorStartPos;
    EXPECT_LE(contents.y + first->WindowPadding.y * 2, firstSize.y + 1);
    settle();
    auto *settled = tooltip();
    ASSERT_NE(settled, nullptr);
    EXPECT_NEAR(firstSize.x, settled->Size.x, 1);
    EXPECT_NEAR(firstSize.y, settled->Size.y, 1);
    EXPECT_NEAR(firstPosition.x, settled->Pos.x, 1);
    EXPECT_NEAR(firstPosition.y, settled->Pos.y, 1);
  }
  void click(ImVec2 point, int button = 0) {
    hover(point);
    ImGui::GetIO().AddMouseButtonEvent(button, true);
    frame();
    ImGui::GetIO().AddMouseButtonEvent(button, false);
    settle();
  }
  void drag(ImVec2 from, ImVec2 to, int button = 0) {
    hover(from);
    ImGui::GetIO().AddMouseButtonEvent(button, true);
    settle(2);
    for (int step = 1; step <= 8; ++step) {
      auto p = from + (to - from) * (step / 8.0F);
      ImGui::GetIO().AddMousePosEvent(p.x, p.y);
      frame();
    }
    settle();
    ImGui::GetIO().AddMouseButtonEvent(button, false);
    settle();
  }
  void key(ImGuiKey key) {
    ImGui::GetIO().AddKeyEvent(key, true);
    frame();
    ImGui::GetIO().AddKeyEvent(key, false);
    settle();
  }
  ImGuiWindow *popup() {
    if (GImGui->OpenPopupStack.empty())
      return nullptr;
    return GImGui->OpenPopupStack.back().Window;
  }
  void expectIcon(EditorID id, bool out, unsigned index, bool filled) {
    auto *pin = internal().FindPin(Access::pin(*ui, id, out, index));
    ImRect icon = pin->m_Bounds;
    float font = ImGui::GetFontSize();
    if (out)
      icon.Min.x = icon.Max.x - font;
    else
      icon.Max.x = icon.Min.x + font;
    icon.Min = internal().ToScreen(icon.Min);
    icon.Max = internal().ToScreen(icon.Max);
    unsigned dark = 0, colored = 0;
    auto &node = *draft->find(id);
    auto color =
        pinIconStyle(out ? node.resultTypes[index] : node.operandTypes[index])
            .color;
    auto *draw = ImGui::FindWindowByName(useHost ? "MLIR graph editor"
                                                 : "Offset test host")
                     ->DrawList;
    for (const auto &vertex : draw->VtxBuffer) {
      if (!icon.Contains(vertex.pos))
        continue;
      dark += vertex.col == IM_COL32(32, 32, 32, 255);
      colored += vertex.col == color;
    }
    EXPECT_GT(colored, 0u);
    if (filled)
      EXPECT_EQ(dark, 0u);
    else
      EXPECT_GT(dark, 0u);
  }
  void panZoom(float wheel) {
    drag(ImVec2(1150, 750), ImVec2(1080, 700), 1);
    hover(ImVec2(700, 450));
    ImGui::GetIO().AddMouseWheelEvent(0, wheel);
    settle(30);
  }
};

TEST_F(GraphEditorUIFrame, ColoredHeaderHasOnlyOperationTitle) {
  auto image = find("imvk.make_image");
  position(image, {100, 100});
  captureText = true;
  hover(body(image));
  EXPECT_NE(renderedText.find("imvk.make_image"), std::string::npos);
  EXPECT_EQ(renderedText.find(" #"), std::string::npos);
  EXPECT_EQ(renderedText.find("Type:"), std::string::npos);
  auto bounds = internal().FindNode(Access::node(*ui, image))->m_Bounds;
  ImRect screen{internal().ToScreen(bounds.Min),
                internal().ToScreen(bounds.Max)};
  ImRect header{ImVec2(FLT_MAX, FLT_MAX), ImVec2(-FLT_MAX, -FLT_MAX)};
  auto *draw = ImGui::FindWindowByName("MLIR graph editor")->DrawList;
  unsigned vertices = 0;
  for (const auto &vertex : draw->VtxBuffer) {
    if (vertex.col == IM_COL32(48, 74, 102, 255) &&
        vertex.pos.x >= screen.Min.x - 1 && vertex.pos.x <= screen.Max.x + 1 &&
        vertex.pos.y >= screen.Min.y - 1 && vertex.pos.y <= screen.Max.y + 1) {
      header.Add(vertex.pos);
      ++vertices;
    }
  }
  EXPECT_GT(vertices, 4u);
  EXPECT_NEAR(header.Min.x, screen.Min.x, 1);
  EXPECT_NEAR(header.Max.x, screen.Max.x, 1);
  EXPECT_NEAR(header.Min.y, screen.Min.y, 1);
  auto input = internal().FindPin(Access::pin(*ui, image, false));
  EXPECT_LT(header.Max.y, internal().ToScreen(input->m_Bounds.Min).y);
  EXPECT_EQ(ed::GetStyle().NodePadding.y, 8); // The header style was scoped.
}

TEST_F(GraphEditorUIFrame,
       SemanticPinsFollowWorkloadBindingsAndExposeTypesOnHover) {
  auto image = *source.entry().getOps<ir::MakeImageOp>().begin();
  ir::WorkloadContract contract;
  contract.kind = ir::WorkloadKind::render;
  contract.bindings = {ir::colorAttachment(),  ir::colorAttachment(),
                       ir::depthAttachment(),  ir::sampledImage(),
                       ir::storageImage(true), ir::combinedImageSampler()};
  // Deliberately reorder results: result positions do not equal binding slots.
  contract.resultBindings = {4, 2, 1, 0};
  auto external = source.declareWorkload("render.semantic", contract);
  ASSERT_TRUE(mlir::succeeded(external));
  ASSERT_TRUE(mlir::succeeded(draft->addDeclaration(*external)));
  llvm::SmallVector<mlir::Value> operands(contract.bindings.size(),
                                          image.getResult());
  auto results = source.call(*external, operands);
  ASSERT_TRUE(mlir::succeeded(results));
  auto render = draft->append(*results->front().getDefiningOp());
  position(render, {100, 300});
  EXPECT_EQ(Access::label(*ui, render, false, 0), "Framebuffer 0");
  EXPECT_EQ(Access::label(*ui, render, false, 1), "Framebuffer 1");
  EXPECT_EQ(Access::label(*ui, render, false, 2), "Depth buffer");
  EXPECT_EQ(Access::label(*ui, render, false, 3), "Sampled image");
  EXPECT_EQ(Access::label(*ui, render, false, 4), "Storage image");
  EXPECT_EQ(Access::label(*ui, render, false, 5), "Combined image/sampler");
  EXPECT_EQ(Access::label(*ui, render, true, 0), "Storage image");
  EXPECT_EQ(Access::label(*ui, render, true, 1), "Depth buffer");
  EXPECT_EQ(Access::label(*ui, render, true, 2), "Framebuffer 1");
  EXPECT_EQ(Access::label(*ui, render, true, 3), "Framebuffer 0");
  auto halfValue = source.halfExtent(source.extent({32, 16, 1}));
  auto half = draft->append(*halfValue.components.getDefiningOp());
  position(half, {700, 300});
  EXPECT_EQ(Access::label(*ui, half, false), "In");
  EXPECT_EQ(Access::label(*ui, half, true), "Out");
  auto make = find("imvk.make_image");
  EXPECT_EQ(Access::label(*ui, make, false, 2), "Layers");
  EXPECT_EQ(Access::label(*ui, make, false, 3), "Mips");
  captureText = true;
  hover(body(render));
  EXPECT_NE(renderedText.find("Framebuffer 0"), std::string::npos);
  EXPECT_NE(renderedText.find("Depth buffer"), std::string::npos);
  EXPECT_EQ(renderedText.find("!imvk.image"), std::string::npos);
  for (float wheel : {0.0F, -2.0F, 4.0F}) {
    panZoom(wheel);
    position(render, internal().ToCanvas({100, 300}));
    position(half, internal().ToCanvas({700, 300}));
    for (bool output : {false, true}) {
      hover(pinPoint(render, output, output ? 1 : 2));
      EXPECT_NE(renderedText.find("Type: !imvk.image"), std::string::npos);
      ImGuiWindow *tooltip = nullptr;
      for (auto *window : GImGui->Windows)
        if (window->Active && !window->Hidden &&
            (window->Flags & ImGuiWindowFlags_Tooltip))
          tooltip = window;
      ASSERT_NE(tooltip, nullptr);
      auto mouse = ImGui::GetIO().MousePos;
      EXPECT_GE(tooltip->Pos.x, 0);
      EXPECT_GE(tooltip->Pos.y, 0);
      EXPECT_LT(std::abs(tooltip->Pos.x - mouse.x), 100);
      EXPECT_LT(std::abs(tooltip->Pos.y - mouse.y), 100);
    }
    hover(pinPoint(half, true));
    EXPECT_NE(renderedText.find("Type: vector<3xi32>"), std::string::npos);
    hover(body(half));
    EXPECT_EQ(renderedText.find("Type:"), std::string::npos);
  }
  EXPECT_EQ(edits, 0u);
}

TEST_F(GraphEditorUIFrame, MeasuredRowsIconsAndHoverHaveNoConflicts) {
  auto image = find("imvk.make_image"), metadata = find("imvk.image_extent");
  auto count = find("arith.constant", 1), format = find("imvk.format");
  position(image, {100, 100});
  position(metadata, {650, 200});
  position(count, {100, 420});
  position(format, {650, 480});
  Access::handles(*ui);
  for (auto id : {image, metadata, count, format}) {
    hover(body(id));
    auto &node = *draft->find(id);
    auto bounds = internal().FindNode(Access::node(*ui, id))->m_Bounds;
    for (unsigned i = 0; i < node.resultTypes.size(); ++i) {
      auto *pin = internal().FindPin(Access::pin(*ui, id, true, i));
      EXPECT_NEAR(pin->m_Bounds.Max.x,
                  bounds.Max.x - ed::GetStyle().NodePadding.z, 1);
      EXPECT_NEAR(pin->m_Pivot.GetWidth(), 0, .01);
      if (i < node.inputs.size()) {
        auto *input = internal().FindPin(Access::pin(*ui, id, false, i));
        EXPECT_LT(input->m_Bounds.Max.x, pin->m_Bounds.Min.x);
        EXPECT_NEAR(input->m_Bounds.Min.y, pin->m_Bounds.Min.y, 1);
      }
      hover(pinPoint(id, true, i));
      EXPECT_EQ(ed::GetHoveredPin(), Access::pin(*ui, id, true, i));
    }
    for (unsigned i = 0; i < node.inputs.size(); ++i) {
      hover(pinPoint(id, false, i));
      EXPECT_EQ(ed::GetHoveredPin(), Access::pin(*ui, id, false, i));
    }
  }
  mlir::Builder b(&context);
  EXPECT_EQ(pinIconStyle(ir::ImageType::get(&context)).shape,
            PinIconShape::square);
  EXPECT_EQ(pinIconStyle(b.getI64Type()).color, IM_COL32(68, 201, 156, 255));
  EXPECT_EQ(pinIconStyle(mlir::VectorType::get({3}, b.getI32Type())).shape,
            PinIconShape::diamond);
  EXPECT_EQ(pinIconStyle(ir::FormatType::get(&context)).shape,
            PinIconShape::roundSquare);
  EXPECT_EQ(pinIconStyle(b.getI32Type()).shape, PinIconShape::triangle);
  EXPECT_EQ(pinIconStyle(b.getF32Type()).color, IM_COL32(190, 190, 190, 255));
  auto before = ed::GetNodePosition(Access::node(*ui, metadata));
  auto other = ed::GetNodePosition(Access::node(*ui, image));
  drag(body(metadata), body(metadata) + ImVec2(48, 32));
  EXPECT_GT(ed::GetNodePosition(Access::node(*ui, metadata)).x, before.x + 20);
  EXPECT_EQ(ed::GetNodePosition(Access::node(*ui, image)).x, other.x);
  EXPECT_EQ(edits, 0u); // Moving presentation never dirties the graph.
}

TEST_F(GraphEditorUIFrame,
       SemanticLabelsAndEveryOutputStayAlignedAtMultipleZooms) {
  mlir::Builder b(&context);
  auto extent = mlir::VectorType::get({3}, b.getI32Type());
  auto imageType = ir::ImageType::get(&context);
  auto format = ir::FormatType::get(&context);
  auto longType = mlir::TupleType::get(
      &context, {imageType, extent, format, b.getI64Type()});
  // Valid builtin cast fixture with 1/N pins, including an unknown UI type.
  auto image = *source.entry().getOps<ir::MakeImageOp>().begin();
  auto prototype = source.builder().create<mlir::UnrealizedConversionCastOp>(
      source.location(),
      mlir::TypeRange{longType, imageType, b.getI64Type(), extent, format,
                      b.getI32Type()},
      mlir::ValueRange{image.getResult()});
  auto asymmetric = draft->append(*prototype.getOperation());
  auto screen =
      draft->append(*source.screenExtent().components.getDefiningOp());
  size = {2400, 1500};
  settle();
  float minScale = 10, maxScale = 0;
  for (float wheel : {0.0F, -5.0F, -3.0F, 4.0F}) {
    panZoom(wheel);
    minScale = (std::min)(minScale, internal().GetView().Scale);
    maxScale = (std::max)(maxScale, internal().GetView().Scale);
    position(asymmetric, internal().ToCanvas({80, 120}));
    position(screen, internal().ToCanvas({80, 900}));
    for (auto id : {asymmetric, screen}) {
      auto bounds = internal().FindNode(Access::node(*ui, id))->m_Bounds;
      auto &node = *draft->find(id);
      for (unsigned i = 0; i < node.resultTypes.size(); ++i) {
        auto *pin = internal().FindPin(Access::pin(*ui, id, true, i));
        EXPECT_NEAR(pin->m_Bounds.Max.x,
                    bounds.Max.x - ed::GetStyle().NodePadding.z, 1);
        if (i < node.inputs.size()) {
          auto *input = internal().FindPin(Access::pin(*ui, id, false, i));
          EXPECT_LT(input->m_Bounds.Max.x, pin->m_Bounds.Min.x);
        }
        hover(pinPoint(id, true, i));
        EXPECT_EQ(ed::GetHoveredPin(), Access::pin(*ui, id, true, i));
        expectIcon(id, true, i, false);
      }
      std::cout << "geometry owner=" << id
                << " canvas-scale=" << internal().GetView().Scale
                << " right=" << bounds.Max.x - ed::GetStyle().NodePadding.z
                << '\n';
    }
  }
  EXPECT_LT(minScale, 1);
  EXPECT_GT(maxScale, 1);
}

TEST_F(GraphEditorUIFrame, RealLinkGesturesReplaceFanOutRejectAndDelete) {
  auto image = find("imvk.make_image");
  auto *node = draft->find(image);
  auto first = *node->inputs[2];
  auto second = *node->inputs[3];
  auto format = find("imvk.format");
  position(first.node, {80, 120});
  position(second.node, {80, 400});
  position(image, {600, 220});
  position(format, {80, 650});
  // Input -> output and replacement of a different occupied input.
  drag(pinPoint(image, false, 2), pinPoint(second.node, true));
  EXPECT_EQ(draft->find(image)->inputs[2], second);
  EXPECT_TRUE(Access::connected(*ui, second.node));
  // Output -> input, and one result feeding two inputs.
  drag(pinPoint(first.node, true), pinPoint(image, false, 3));
  EXPECT_EQ(draft->find(image)->inputs[3], first);
  drag(pinPoint(first.node, true), pinPoint(image, false, 2));
  EXPECT_EQ(draft->find(image)->inputs[2], first);
  EXPECT_FALSE(Access::connected(*ui, second.node));
  expectIcon(first.node, true, 0, true);
  expectIcon(second.node, true, 0, false);
  expectIcon(image, false, 2, true);
  EXPECT_TRUE(mlir::succeeded(draft->commit()));
  auto acceptedEdits = edits;
  EXPECT_EQ(acceptedEdits, 3u);
  drag(pinPoint(format, true), pinPoint(image, false, 2)); // incompatible type
  drag(pinPoint(first.node, true), pinPoint(second.node, true)); // same kind
  drag(pinPoint(image, false, 2), pinPoint(image, false, 3));    // two inputs
  auto clone = find("imvk.clone_image");
  position(clone, {1000, 550});
  drag(pinPoint(clone, true), pinPoint(clone, false)); // type-correct self-link
  EXPECT_EQ(edits, acceptedEdits);
  auto *link = internal().FindLink(Access::link(*ui, image, 2));
  auto midpoint =
      internal().ToScreen(ImCubicBezierSample(link->GetCurve(), .5F));
  click(midpoint);
  EXPECT_TRUE(ed::IsLinkSelected(Access::link(*ui, image, 2)));
  key(ImGuiKey_Delete);
  EXPECT_FALSE(draft->find(image)->inputs[2]);
  EXPECT_EQ(edits, acceptedEdits + 1);
  expectIcon(image, false, 2, false);
  expectIcon(first.node, true, 0, true); // The other consumer still uses it.
  // Deleting a producer disconnects every downstream input, leaves the others.
  click(body(first.node));
  key(ImGuiKey_Delete);
  EXPECT_EQ(draft->find(first.node), nullptr);
  EXPECT_FALSE(draft->find(image)->inputs[3]);
  auto terminator = find("func.return");
  position(terminator, {600, 650});
  click(body(terminator));
  key(ImGuiKey_Delete);
  EXPECT_NE(draft->find(terminator), nullptr);
}

TEST_F(GraphEditorUIFrame, VariadicInputPreviewCommitsOnlyOnLinkAcceptance) {
  auto image = find("imvk.make_image");
  auto clone = find("imvk.clone_image");
  auto returned = find("func.return");
  auto format = find("imvk.format");
  position(image, {80, 120});
  position(clone, {80, 450});
  position(returned, {650, 200});
  position(format, {650, 450});
  auto start = [&](EditorID id, std::optional<ImVec2> to = std::nullopt) {
    auto from = pinPoint(id, true);
    hover(from);
    ImGui::GetIO().AddMouseButtonEvent(0, true);
    settle(2);
    hover(to.value_or(from + ImVec2(50, 30)));
  };
  auto release = [&] {
    ImGui::GetIO().AddMouseButtonEvent(0, false);
    settle();
  };
  auto preview = Access::pin(*ui, returned, false, 1);
  auto live = [&] {
    auto *pin = internal().FindPin(preview);
    return pin && pin->m_IsLive;
  };
  EXPECT_FALSE(live());
  start(format); // Return only accepts images.
  EXPECT_FALSE(live());
  release();
  EXPECT_EQ(edits, 0u);
  start(clone);
  ASSERT_TRUE(live());
  EXPECT_EQ(draft->find(returned)->inputs.size(), 1u);
  EXPECT_EQ(draft->find(returned)->operandTypes.size(), 1u);
  EXPECT_EQ(draft->find(image)->inputs.size(), 5u);
  EXPECT_EQ(edits, 0u);
  captureText = true;
  // Node bodies produce neither a new-link query nor a new-node query. The
  // source and its compatible previews must survive these gaps for the whole
  // drag, including moving back and forth between bodies and pins.
  for (auto point : {body(returned), body(image), body(clone),
                     pinPoint(returned, false, 1), body(returned)}) {
    hover(point);
    EXPECT_TRUE(live());
    EXPECT_NE(renderedText.find("+ Output"), std::string::npos);
    EXPECT_EQ(draft->find(returned)->inputs.size(), 1u);
    EXPECT_EQ(edits, 0u);
  }
  hover(pinPoint(returned, false, 1));
  EXPECT_NE(renderedText.find("+ Output"), std::string::npos);
  hover(body(returned)); // Dropping on a body must still cancel the preview.
  release();
  EXPECT_FALSE(live());
  EXPECT_EQ(draft->find(returned)->inputs.size(), 1u);
  EXPECT_EQ(edits, 0u);
  EXPECT_TRUE(mlir::succeeded(draft->commit()));

  // A fast move directly into a node body must work before either query has
  // had a chance to expose the dragged endpoint over the background.
  start(clone, body(returned));
  ASSERT_TRUE(live());
  hover(pinPoint(returned, false, 1));
  EXPECT_EQ(edits, 0u); // Hovering a valid target is still just a preview.
  release();
  ASSERT_EQ(draft->find(returned)->inputs.size(), 2u);
  EXPECT_EQ(draft->find(returned)->inputs[1], (ir::editor::DraftPin{clone, 0}));
  EXPECT_EQ(edits, 1u);
  EXPECT_TRUE(live()); // The preview's handle becomes the real input handle.
  EXPECT_TRUE(mlir::succeeded(draft->commit()));
  hover(pinPoint(returned, false, 1));
  EXPECT_NE(renderedText.find("Type: !imvk.image"), std::string::npos);

  start(image);
  hover(pinPoint(returned, false, 2));
  release();
  ASSERT_EQ(draft->find(returned)->inputs.size(), 3u);
  EXPECT_EQ(edits, 2u);
  EXPECT_TRUE(mlir::succeeded(draft->commit()));
}

TEST_F(GraphEditorUIFrame,
       VariadicDeletionCompactsPortsAndKeepsSurvivingHandles) {
  auto image = find("imvk.make_image");
  auto clone = find("imvk.clone_image");
  auto returned = find("func.return");
  ASSERT_TRUE(draft->connect(returned, 1, {clone, 0}));
  ASSERT_TRUE(draft->connect(returned, 2, {image, 0}));
  ASSERT_TRUE(draft->connect(returned, 3, {clone, 0}));
  position(image, {80, 120});
  position(clone, {80, 450});
  position(returned, {650, 200});
  auto keptPin = Access::pin(*ui, returned, false, 2);
  auto keptLink = Access::link(*ui, returned, 2);
  // Delete nonadjacent links together: all reported indices predate compaction.
  click(body(returned));
  ed::ClearSelection();
  ed::SelectLink(Access::link(*ui, returned, 1));
  ed::SelectLink(Access::link(*ui, returned, 3), true);
  key(ImGuiKey_Delete);
  ASSERT_EQ(draft->find(returned)->inputs.size(), 2u);
  EXPECT_EQ(draft->find(returned)->inputs[1], (ir::editor::DraftPin{image, 0}));
  EXPECT_EQ(Access::pin(*ui, returned, false, 1), keptPin);
  EXPECT_EQ(Access::link(*ui, returned, 1), keptLink);
  auto *hidden = internal().FindPin(Access::pin(*ui, returned, false, 2));
  EXPECT_TRUE(!hidden || !hidden->m_IsLive);
  EXPECT_TRUE(mlir::succeeded(draft->commit()));

  // Re-add inputs after compaction, then delete their common producer.
  ASSERT_TRUE(draft->connect(returned, 2, {clone, 0}));
  ASSERT_TRUE(draft->connect(returned, 3, {clone, 0}));
  settle();
  click(body(clone));
  key(ImGuiKey_Delete);
  EXPECT_EQ(draft->find(clone), nullptr);
  ASSERT_EQ(draft->find(returned)->inputs.size(), 2u);
  EXPECT_TRUE(mlir::succeeded(draft->commit()));
  ed::ClearSelection();
  ed::SelectLink(Access::link(*ui, returned, 0));
  ed::SelectLink(Access::link(*ui, returned, 1), true);
  key(ImGuiKey_Delete);
  EXPECT_TRUE(draft->find(returned)->inputs.empty());
  EXPECT_TRUE(draft->find(returned)->operandTypes.empty());
  EXPECT_TRUE(mlir::succeeded(draft->commit()));

  // Even an empty Return can receive a new first image via its temporary port.
  auto from = pinPoint(image, true);
  hover(from);
  ImGui::GetIO().AddMouseButtonEvent(0, true);
  settle(2);
  hover(from + ImVec2(50, 30));
  hover(pinPoint(returned, false, 0));
  ImGui::GetIO().AddMouseButtonEvent(0, false);
  settle();
  ASSERT_EQ(draft->find(returned)->inputs.size(), 1u);
  EXPECT_EQ(draft->find(returned)->inputs[0], (ir::editor::DraftPin{image, 0}));
  EXPECT_TRUE(mlir::succeeded(draft->commit()));
}

TEST_F(GraphEditorUIFrame,
       ReturnNamesAndPresentationAreEditableWithoutRelinking) {
  auto returned = find("func.return");
  auto clone = find("imvk.clone_image");
  ASSERT_TRUE(draft->connect(returned, 1, {clone, 0}));
  position(returned, {100, 200});
  captureText = true;
  settle();
  auto inputs = draft->find(returned)->inputs;
  auto namePoint = [&](unsigned index) {
    auto *pin = internal().FindPin(Access::pin(*ui, returned, false, index));
    return internal().ToScreen(
        {pin->m_Bounds.Max.x + ImGui::GetStyle().ItemInnerSpacing.x + 20,
         pin->m_Pivot.GetCenter().y});
  };
  auto presentPoint = [&](unsigned index) {
    auto bounds = internal().FindNode(Access::node(*ui, returned))->m_Bounds;
    auto *pin = internal().FindPin(Access::pin(*ui, returned, false, index));
    return internal().ToScreen(
        {bounds.Max.x - 8 - ImGui::CalcTextSize("Present").x -
             ImGui::GetStyle().ItemInnerSpacing.x - ImGui::GetFrameHeight() / 2,
         pin->m_Pivot.GetCenter().y});
  };
  auto typeName = [&](unsigned index, const std::string &name) {
    click(namePoint(index));
    ImGui::GetIO().AddKeyEvent(ImGuiMod_Ctrl, true);
    key(ImGuiKey_A);
    ImGui::GetIO().AddKeyEvent(ImGuiMod_Ctrl, false);
    key(ImGuiKey_Backspace);
    ImGui::GetIO().AddInputCharactersUTF8(name.c_str());
    settle();
  };
  EXPECT_EQ(Access::label(*ui, returned, false), "color");
  EXPECT_EQ(Access::label(*ui, returned, false, 1), "output0");
  typeName(0, "beauty");
  EXPECT_EQ(draft->outputName(0), "color"); // Still typing.
  EXPECT_EQ(edits, 0u);
  key(ImGuiKey_Enter);
  EXPECT_EQ(draft->outputName(0), "beauty");
  EXPECT_EQ(Access::label(*ui, returned, false), "beauty");
  EXPECT_EQ(draft->presentedOutput(), 0u);
  typeName(1, "beauty");
  key(ImGuiKey_Enter);
  EXPECT_EQ(draft->outputName(1), "output0");
  EXPECT_NE(renderedText.find("Use a unique, nonempty name."),
            std::string::npos);
  typeName(1, "");
  key(ImGuiKey_Enter);
  EXPECT_EQ(draft->outputName(1), "output0");
  EXPECT_TRUE(mlir::succeeded(draft->commit()));
  std::string longName(300, 'x');
  typeName(1, longName);
  // Clicking the presentation control also commits a valid name on blur.
  click(presentPoint(1));
  EXPECT_EQ(draft->outputName(1), longName);
  EXPECT_EQ(draft->presentedOutput(), 1u);
  EXPECT_EQ(renderedText.find("Use a unique, nonempty name."),
            std::string::npos);
  EXPECT_EQ(draft->find(returned)->inputs, inputs);
  EXPECT_TRUE(mlir::succeeded(draft->commit()));
  typeName(0, "cancelled");
  key(ImGuiKey_Escape);
  EXPECT_EQ(draft->outputName(0), "beauty");
  auto *first = internal().FindPin(Access::pin(*ui, returned, false, 0));
  click(internal().ToScreen(
      {first->m_Bounds.Min.x + ImGui::GetFrameHeight() / 2,
       first->m_Pivot.GetCenter().y - ImGui::GetFrameHeightWithSpacing()}));
  EXPECT_FALSE(draft->presentedOutput());
  click(presentPoint(0));
  EXPECT_EQ(draft->presentedOutput(), 0u);
  EXPECT_EQ(draft->find(returned)->inputs, inputs);
  EXPECT_TRUE(mlir::succeeded(draft->commit()));
}

TEST_F(GraphEditorUIFrame, ReturnNameTooltipUsesScreenSpaceAfterPanAndZoom) {
  auto returned = find("func.return");
  useHost = false;
  offset = {170, 95};
  captureText = true;
  settle();
  for (float wheel : {0.0F, -2.0F, 4.0F}) {
    panZoom(wheel);
    position(returned, internal().ToCanvas({350, 250}));
    auto *pin = internal().FindPin(Access::pin(*ui, returned, false));
    hover(internal().ToScreen(
        {pin->m_Bounds.Max.x + ImGui::GetStyle().ItemInnerSpacing.x + 20,
         pin->m_Pivot.GetCenter().y}));
    EXPECT_NE(renderedText.find(
                  "Export name. Press Enter or leave the field to save."),
              std::string::npos);
    ImGuiWindow *tooltip = nullptr;
    for (auto *window : GImGui->Windows)
      if (window->Active && !window->Hidden &&
          (window->Flags & ImGuiWindowFlags_Tooltip))
        tooltip = window;
    ASSERT_NE(tooltip, nullptr);
    auto mouse = ImGui::GetIO().MousePos;
    EXPECT_GE(tooltip->Pos.x, mouse.x);
    EXPECT_LE(tooltip->Pos.x, mouse.x + 40);
    EXPECT_GE(tooltip->Pos.y, mouse.y);
    EXPECT_LE(tooltip->Pos.y, mouse.y + 40);
    EXPECT_LE(tooltip->Pos.x + tooltip->Size.x, size.x);
    EXPECT_LE(tooltip->Pos.y + tooltip->Size.y, size.y);
  }
  hover({1150, 750});
  EXPECT_EQ(
      renderedText.find("Export name. Press Enter or leave the field to save."),
      std::string::npos);
  EXPECT_EQ(edits, 0u);
}

TEST_F(GraphEditorUIFrame, PopupsFollowPanZoomFilterSelectionDismissAndReopen) {
  auto format = find("imvk.format");
  auto workload = find("imvk.host_call");
  useHost = false;
  offset = {45, 70};
  position(format, {250, 220});
  position(workload, {750, 220});
  for (float wheel : {0.0F, -2.0F, 4.0F}) {
    panZoom(wheel);
    position(format, internal().ToCanvas({250, 220}));
    position(workload, internal().ToCanvas({800, 220}));
    for (auto id : {format, workload}) {
      auto trigger = Access::trigger(*ui, id);
      click(trigger.GetCenter());
      ASSERT_NE(popup(), nullptr);
      auto *window = popup();
      EXPECT_GE(window->Pos.x, 0);
      EXPECT_GE(window->Pos.y, 0);
      EXPECT_LE(window->Pos.x + window->Size.x, size.x + 1);
      EXPECT_LE(window->Pos.y + window->Size.y, size.y + 1);
      EXPECT_NEAR(window->Pos.x, trigger.Min.x, 2);
      EXPECT_NEAR(window->Size.x, trigger.GetWidth(), 2);
      EXPECT_NEAR(window->Pos.y,
                  trigger.Max.y + ImGui::GetStyle().ItemSpacing.y, 2);
      std::cout << "popup owner=" << id << " zoom=" << ed::GetCurrentZoom()
                << " trigger=" << trigger.Min.x << ',' << trigger.Max.y
                << " popup=" << window->Pos.x << ',' << window->Pos.y << '\n';
      key(ImGuiKey_Escape);
      EXPECT_EQ(popup(), nullptr);
    }
  }
  // Filter and select through the actual text input/list, not attribute
  // setters.
  click(Access::trigger(*ui, format).GetCenter());
  ASSERT_NE(popup(), nullptr);
  auto pos = popup()->Pos + ImGui::GetStyle().WindowPadding;
  click(pos + ImVec2(30, ImGui::GetFrameHeight() * .5F));
  ImGui::GetIO().AddInputCharactersUTF8("R8G8B8A8_UNORM");
  settle();
  click(pos + ImVec2(60, ImGui::GetFrameHeightWithSpacing() +
                             ImGui::GetTextLineHeight() * .5F));
  EXPECT_EQ(
      mlir::cast<ir::FormatAttr>(draft->find(format)->attributes.get("value"))
          .getValue(),
      37u);
  EXPECT_EQ(popup(), nullptr);
  click(Access::trigger(*ui, workload).GetCenter());
  ASSERT_NE(popup(), nullptr);
  pos = popup()->Pos + ImGui::GetStyle().WindowPadding;
  click(pos + ImVec2(50, ImGui::GetTextLineHeightWithSpacing() * 1.5F));
  EXPECT_EQ(mlir::cast<mlir::FlatSymbolRefAttr>(
                draft->find(workload)->attributes.get("callee"))
                .getValue(),
            "host.beta");
  EXPECT_EQ(popup(), nullptr);
  EXPECT_TRUE(mlir::succeeded(draft->commit()));
  click(Access::trigger(*ui, workload).GetCenter());
  click({1300, 800});
  EXPECT_EQ(popup(), nullptr);
  // Apply replaces the runtime's ImGui context while retaining the
  // editor and semantic popup state. Reopen both kinds in the new context.
  ImGui::DestroyContext(imgui);
  initImGui();
  settle(30);
  for (auto id : {format, workload}) {
    auto trigger = Access::trigger(*ui, id);
    click(trigger.GetCenter());
    ASSERT_NE(popup(), nullptr);
    EXPECT_NEAR(popup()->Pos.y, trigger.Max.y + ImGui::GetStyle().ItemSpacing.y,
                2);
    key(ImGuiKey_Escape);
  }
}

TEST_F(GraphEditorUIFrame, EdgePopupsCreationPositionAndDeletedOwner) {
  auto format = find("imvk.format");
  panZoom(-2);
  position(format, internal().ToCanvas({size.x - 120, size.y - 120}));
  auto trigger = Access::trigger(*ui, format);
  click({(trigger.Min.x + (std::min)(trigger.Max.x, size.x - 8)) * .5F,
         trigger.GetCenter().y});
  ASSERT_NE(popup(), nullptr);
  EXPECT_LT(popup()->Pos.y, trigger.Min.y);
  EXPECT_LT(popup()->Pos.x, trigger.Min.x);
  EXPECT_LE(popup()->Pos.x + popup()->Size.x, size.x);
  EXPECT_LE(popup()->Pos.y + popup()->Size.y, size.y);
  key(ImGuiKey_Escape);
  // Reopen after dragging, then remove the owner while its popup is live.
  drag(body(format), body(format) - ImVec2(60, 30));
  click(Access::trigger(*ui, format).GetCenter());
  ASSERT_NE(popup(), nullptr);
  EXPECT_TRUE(draft->erase(format));
  settle();
  EXPECT_EQ(popup(), nullptr);
  std::set<EditorID> before;
  for (const auto &node : draft->nodes())
    before.insert(node.id);
  ImVec2 open{450, 450};
  auto expected = internal().ToCanvas(open);
  click(open, 1);
  ASSERT_NE(popup(), nullptr);
  EXPECT_NEAR(popup()->Pos.x, open.x, 3);
  EXPECT_NEAR(popup()->Pos.y, open.y, 3);
  click(popup()->Pos + ImGui::GetStyle().WindowPadding + ImVec2(40, 6));
  EXPECT_EQ(draft->nodes().size(), before.size() + 1);
  for (const auto &node : draft->nodes()) {
    if (before.contains(node.id))
      continue;
    auto actual = ed::GetNodePosition(Access::node(*ui, node.id));
    EXPECT_NEAR(actual.x, expected.x, 1);
    EXPECT_NEAR(actual.y, expected.y, 1);
    settle();
    auto retained = ed::GetNodePosition(Access::node(*ui, node.id));
    EXPECT_EQ(actual.x, retained.x);
    EXPECT_EQ(actual.y, retained.y);
  }
}

TEST_F(GraphEditorUIFrame, HostTracksResizeAndLeavesAuxiliaryWindowsReachable) {
  auto original = ImGui::GetStyle();
  auto format = find("imvk.format");
  position(format, {400, 200});
  click(Access::trigger(*ui, format).GetCenter());
  ASSERT_NE(popup(), nullptr);
  auxiliary = true;
  for (auto dimensions : {ImVec2(800, 600), ImVec2(1700, 1000),
                          ImVec2(420, 300), ImVec2(0, 0), ImVec2(800, 600)}) {
    size = dimensions;
    settle();
    auto *host = ImGui::FindWindowByName("MLIR graph editor");
    EXPECT_EQ(host->Pos.x, ImGui::GetMainViewport()->Pos.x);
    EXPECT_EQ(host->Pos.y, ImGui::GetMainViewport()->Pos.y);
    if (size.x > 0)
      EXPECT_EQ(host->Size.x, size.x);
    if (size.y > 0)
      EXPECT_EQ(host->Size.y, size.y);
    EXPECT_EQ(host->WindowBorderSize, 0);
    EXPECT_EQ(host->WindowRounding, 0);
    EXPECT_EQ(ImGui::GetStyle().WindowBorderSize, original.WindowBorderSize);
    EXPECT_EQ(ImGui::GetStyle().WindowRounding, original.WindowRounding);
  }
  hover({60, 75});
  EXPECT_EQ(popup(), nullptr);
  ASSERT_NE(GImGui->HoveredWindow, nullptr);
  EXPECT_STREQ(GImGui->HoveredWindow->Name, "Scene preview");
}

TEST_F(GraphEditorUIFrame, StableDisjointHighIDsFocusApplyFailureAndOverflow) {
  ui.reset();
  draft.reset();
  uint64_t semantic = static_cast<uint64_t>(INT64_MAX) - 1000;
  for (auto &operation : source.entry().getBody().front()) {
    operation.setAttr("imvk.editor_id",
                      source.builder().getI64IntegerAttr(semantic));
    semantic += 3;
  }
  draft = std::make_unique<ir::editor::GraphDraft>(source.module());
  ui = std::make_unique<GraphEditorUI>(*draft, choices);
  // A fresh editor removes the preceding low-ID fixture's geometry.
  ed::DestroyEditor(editor);
  ed::Config config;
  config.SettingsFile = nullptr;
  editor = ed::CreateEditor(&config);
  ed::SetCurrentEditor(editor);
  for (const auto &node : draft->nodes())
    Access::position(*ui, node.id, {-4000, -4000});
  auto image = find("imvk.make_image");
  position(image, {100, 200});
  auto raw = Access::node(*ui, image);
  auto handles = Access::handles(*ui);
  EXPECT_TRUE(ui->focus(image));
  EXPECT_TRUE(ed::IsNodeSelected(raw));
  settle(30);
  hover(body(image));
  auto beforeDrag = ed::GetNodePosition(raw);
  drag(body(image), body(image) + ImVec2(48, 32));
  EXPECT_GT(ed::GetNodePosition(raw).x, beforeDrag.x + 20);
  EXPECT_FALSE(ui->focus(42));
  auto committed = draft->commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  // Replacing a runtime creates another ImGui context. The editor's
  // semantic maps and node positions must survive it.
  ImGui::DestroyContext(imgui);
  initImGui();
  settle();
  auto input = *draft->find(image)->inputs[0];
  draft->disconnect(image, 0);
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(mlir::failed(draft->commit()));
  EXPECT_TRUE(draft->connect(image, 0, input));
  auto appended = draft->append(*source.integer(9).getDefiningOp());
  settle();
  EXPECT_TRUE(draft->erase(appended));
  settle();
  auto newID = draft->append(*source.integer(10).getDefiningOp());
  EXPECT_NE(Access::node(*ui, appended), Access::node(*ui, newID));
  ui->untangle();
  settle();
  EXPECT_EQ(Access::node(*ui, image), raw);
  auto after = Access::handles(*ui);
  EXPECT_TRUE(std::includes(after.begin(), after.end(), handles.begin(),
                            handles.end()));
  Access::overflow(*ui);
}
TEST_F(GraphEditorUIFrame,
       WorkspaceResizesAndDiagnosticsHighlightExactPinsAndLinks) {
  workspace = std::make_unique<GraphDebugUI>();
  auto committed = draft->commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  workspace->beginAttempt(graph::debug::source(**committed));
  auto compiled = graph::compile(**committed);
  ASSERT_TRUE(mlir::succeeded(compiled));
  workspace->setCompilation(graph::debug::inspect(compiled->module()));
  auto image = find("imvk.make_image");
  auto producer = *draft->find(image)->inputs[1];
  GraphDiagnostic diagnostic{"Compilation", "invalid operand 1", ""};
  diagnostic.source = image;
  diagnostic.operand = 1;
  workspace->addDiagnostic(std::move(diagnostic));
  for (auto dimensions :
       {ImVec2(1400, 900), ImVec2(800, 600), ImVec2(1800, 1100)}) {
    size = dimensions;
    settle();
    EXPECT_EQ(GraphDebugUITestAccess::selection(*workspace), image);
    EXPECT_TRUE(Access::pinError(*ui, image, false, 1));
    EXPECT_FALSE(Access::pinError(*ui, image, false, 0));
    EXPECT_TRUE(Access::pinError(*ui, producer.node, true, producer.result));
    unsigned panels = 0;
    for (auto *window : GImGui->Windows) {
      auto *leaf = std::strrchr(window->Name, '/');
      if (window->Active && leaf &&
          (std::strstr(leaf, "/Code panel_") ||
           std::strstr(leaf, "/Graph panel_") ||
           std::strstr(leaf, "/Debug inspector_"))) {
        EXPECT_GT(window->Size.x, 100);
        EXPECT_GT(window->Size.y, 100);
        EXPECT_GE(window->Pos.x, 0);
        EXPECT_LE(window->Pos.x + window->Size.x, size.x + 1);
        EXPECT_LE(window->Pos.y + window->Size.y, size.y + 1);
        ++panels;
      }
    }
    EXPECT_EQ(panels, 3u);
  }
}
TEST_F(GraphEditorUIFrame, CompiledWorkspaceRejectsDeleteAndConnectionEditing) {
  workspace = std::make_unique<GraphDebugUI>();
  auto committed = draft->commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  workspace->beginAttempt(graph::debug::source(**committed));
  auto compiled = graph::compile(**committed);
  ASSERT_TRUE(mlir::succeeded(compiled));
  workspace->setCompilation(graph::debug::inspect(compiled->module()));
  GraphDebugUITestAccess::compiledTab(*workspace);
  settle();
  const auto ir = GraphDebugUITestAccess::compiled(*workspace).ir.text;
  auto count = draft->nodes().size();
  auto *compiledContext = reinterpret_cast<detail::EditorContext *>(
      GraphDebugUITestAccess::editor(*workspace));
  ed::SetCurrentEditor(GraphDebugUITestAccess::editor(*workspace));
  auto nodes = ed::GetNodeCount();
  // The graph is still a real node-editor canvas; delete has no mutation path.
  ed::SetCurrentEditor(GraphDebugUITestAccess::editor(*workspace));
  ed::NodeId first;
  ASSERT_GT(ed::GetOrderedNodeIds(&first, 1), 0);
  ed::SelectNode(first);
  auto bounds = compiledContext->FindNode(first)->m_Bounds;
  auto from = compiledContext->ToScreen(bounds.GetCenter());
  click(from);
  key(ImGuiKey_Delete);
  drag(from, from + ImVec2(40, 35));
  EXPECT_EQ(draft->nodes().size(), count);
  EXPECT_EQ(GraphDebugUITestAccess::compiled(*workspace).ir.text, ir);
  ed::SetCurrentEditor(GraphDebugUITestAccess::editor(*workspace));
  EXPECT_EQ(ed::GetNodeCount(), nodes);
  ed::SetCurrentEditor(editor);
}
TEST_F(GraphEditorUIFrame, WorkspaceKeepsFailedAttemptAndBoundsRuntimeHistory) {
  workspace = std::make_unique<GraphDebugUI>();
  workspace->beginAttempt(graph::debug::source(*draft));
  auto image = find("imvk.make_image");
  GraphDiagnostic error{"Materialization", "callback failed", "editor.node"};
  error.source = image;
  workspace->addDiagnostic(error);
  graph::RuntimeStatistics statistics;
  statistics.stagesMeasured = true;
  statistics.stages.push_back({1, image, "test CPU stage", .25});
  graph::ResourceStatistics resource;
  resource.extent = {800, 600, 1};
  resource.format = 37;
  resource.liveBytes = 800 * 600 * 4;
  statistics.resources.push_back(resource);
  for (unsigned i = 0; i < 300; ++i) {
    statistics.frame = i + 1;
    statistics.succeeded = i != 299;
    statistics.cpuMilliseconds = 1;
    workspace->recordRuntime(statistics);
  }
  settle();
  EXPECT_EQ(GraphDebugUITestAccess::history(*workspace), 240u);
  ASSERT_EQ(GraphDebugUITestAccess::diagnostics(*workspace).size(), 1u);
  EXPECT_EQ(GraphDebugUITestAccess::diagnostics(*workspace)[0].message,
            "callback failed");
  EXPECT_EQ(GraphDebugUITestAccess::selection(*workspace), image);
  auto selectTab = [&](const char *name) {
    bool selected = false;
    for (int i = 0; i < GImGui->TabBars.GetBufSize(); ++i) {
      auto *bar = GImGui->TabBars.GetByIndex(i);
      for (auto &tab : bar->Tabs)
        if (std::strcmp(ImGui::TabBarGetTabName(bar, &tab), name) == 0) {
          bar->NextSelectedTabId = tab.ID;
          selected = true;
        }
    }
    EXPECT_TRUE(selected);
    captureText = true;
    settle();
  };
  selectTab("Runtime");
  EXPECT_NE(renderedText.find("CPU recording"), std::string::npos);
  selectTab("Compilation / resources");
  EXPECT_NE(renderedText.find("Known owned image payload"), std::string::npos);
}
TEST_F(GraphEditorUIFrame, WorkspaceRestoresAllTabsAfterContextRecreation) {
  workspace = std::make_unique<GraphDebugUI>();
  workspace->beginAttempt(graph::debug::source(*draft));
  settle();
  auto select = [&](const char *name) {
    bool found = false;
    for (int i = 0; i < GImGui->TabBars.GetBufSize(); ++i) {
      auto *bar = GImGui->TabBars.GetByIndex(i);
      for (auto &tab : bar->Tabs)
        if (std::strcmp(ImGui::TabBarGetTabName(bar, &tab), name) == 0) {
          bar->NextSelectedTabId = tab.ID;
          found = true;
        }
    }
    EXPECT_TRUE(found);
    settle();
  };
  auto selected = [&](const char *name) {
    for (int i = 0; i < GImGui->TabBars.GetBufSize(); ++i) {
      auto *bar = GImGui->TabBars.GetByIndex(i);
      for (auto &tab : bar->Tabs)
        if (std::strcmp(ImGui::TabBarGetTabName(bar, &tab), name) == 0)
          return bar->SelectedTabId == tab.ID;
    }
    return false;
  };
  for (auto graph : {"Compiled graph", "Scene preview", "Editable source"}) {
    select("Compiled MLIR");
    select("Runtime");
    select(graph);
    for (auto dimensions : {ImVec2(900, 600), ImVec2(1600, 1000)}) {
      size = dimensions;
      // Recreate exactly the disposable UI state replaced by materialization.
      ImGui::DestroyContext(imgui);
      initImGui();
      settle();
      EXPECT_TRUE(selected("Compiled MLIR"));
      EXPECT_TRUE(selected("Runtime"));
      EXPECT_TRUE(selected(graph));
      EXPECT_EQ(ImGui::FindWindowByName("Scene preview"), nullptr);
    }
  }
}
TEST_F(GraphEditorUIFrame, FooterControlsTargetActiveGraphAndPreview) {
  workspace = std::make_unique<GraphDebugUI>();
  workspaceToolbar = captureText = true;
  auto committed = draft->commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  auto compiled = graph::compile(**committed);
  ASSERT_TRUE(mlir::succeeded(compiled));
  workspace->setCompilation(graph::debug::inspect(compiled->module()));
  GraphDebugUITestAccess::compiledTab(*workspace);
  settle();
  auto *compiledEditor = GraphDebugUITestAccess::editor(*workspace);
  auto &compiledCanvas =
      *reinterpret_cast<detail::EditorContext *>(compiledEditor);
  auto compiledNode = GraphDebugUITestAccess::node(*workspace, 0);
  const ImVec2 custom{40000, 30000};
  GraphDebugUITestAccess::position(*workspace, 0, custom);
  auto sourceNode = find("imvk.make_image");
  GraphDebugUITestAccess::graphTab(*workspace, 0);
  settle();
  ed::SetCurrentEditor(editor);
  Access::position(*ui, sourceNode, custom);
  settle();
  auto button = [&](bool fit) {
    auto padding = ImGui::GetStyle().FramePadding;
    float width = ImGui::CalcTextSize("Untangle").x + padding.x * 2;
    float x = footerEnd.x + ImGui::GetStyle().ItemSpacing.x;
    if (fit)
      x += width + ImGui::GetStyle().ItemSpacing.x;
    return ImVec2(x + 8, footerEnd.y - ImGui::GetFrameHeight() / 2);
  };
  auto before = internal().GetView();
  click(button(true));
  auto after = internal().GetView();
  EXPECT_TRUE(before.Scale != after.Scale ||
              before.Origin.x != after.Origin.x ||
              before.Origin.y != after.Origin.y);
  ed::SetCurrentEditor(editor);
  EXPECT_EQ(ed::GetNodePosition(Access::node(*ui, sourceNode)).x, custom.x);
  click(button(false));
  ed::SetCurrentEditor(editor);
  auto sourcePosition = ed::GetNodePosition(Access::node(*ui, sourceNode));
  EXPECT_NE(sourcePosition.x, custom.x);
  ed::SetCurrentEditor(compiledEditor);
  EXPECT_EQ(ed::GetNodePosition(compiledNode).x, custom.x);
  GraphDebugUITestAccess::compiledTab(*workspace);
  settle();
  before = compiledCanvas.GetView();
  click(button(true));
  after = compiledCanvas.GetView();
  EXPECT_TRUE(before.Scale != after.Scale ||
              before.Origin.x != after.Origin.x ||
              before.Origin.y != after.Origin.y);
  ed::SetCurrentEditor(compiledEditor);
  EXPECT_EQ(ed::GetNodePosition(compiledNode).x, custom.x);
  click(button(false));
  ed::SetCurrentEditor(compiledEditor);
  EXPECT_NE(ed::GetNodePosition(compiledNode).x, custom.x);
  ed::SetCurrentEditor(editor);
  EXPECT_EQ(ed::GetNodePosition(Access::node(*ui, sourceNode)).x,
            sourcePosition.x);
  EXPECT_FALSE(previewControlsDrawn);
  GraphDebugUITestAccess::graphTab(*workspace, 2);
  settle();
  EXPECT_TRUE(previewControlsDrawn);
  EXPECT_GT(previewControlRect.Min.x, footerEnd.x);
  EXPECT_NEAR(previewControlRect.Max.y, footerEnd.y, 1);
  EXPECT_EQ(renderedText.find("Untangle"), std::string::npos);
  EXPECT_EQ(renderedText.find("Fit"), std::string::npos);
  EXPECT_NE(renderedText.find("Linear filtering"), std::string::npos);
  EXPECT_EQ(edits, 0u);
}
TEST_F(GraphEditorUIFrame,
       LayoutSelectorTargetsActiveViewAndSurvivesRecreation) {
  workspace = std::make_unique<GraphDebugUI>();
  workspaceToolbar = true;
  auto committed = draft->commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  auto compiled = graph::compile(**committed);
  ASSERT_TRUE(mlir::succeeded(compiled));
  workspace->setCompilation(graph::debug::inspect(compiled->module()));
  GraphDebugUITestAccess::compiledTab(*workspace);
  settle();
  auto *compiledEditor = GraphDebugUITestAccess::editor(*workspace);
  auto compiledNode = GraphDebugUITestAccess::node(*workspace, 0);
  const ImVec2 custom{40000, 30000};
  GraphDebugUITestAccess::position(*workspace, 0, custom);
  GraphDebugUITestAccess::graphTab(*workspace, 0);
  settle();
  auto select = [&](GraphLayoutAlgorithm algorithm) {
    auto padding = ImGui::GetStyle().FramePadding;
    auto spacing = ImGui::GetStyle().ItemSpacing.x;
    float x = footerEnd.x + spacing;
    for (const char *name : {"Untangle", "Fit"})
      x += ImGui::CalcTextSize(name).x + 2 * padding.x + spacing;
    click({x + 15, footerEnd.y - ImGui::GetFrameHeight() / 2});
    auto *menu = popup();
    ASSERT_NE(menu, nullptr);
    float row = algorithm == GraphLayoutAlgorithm::compact ? .5F : 1.5F;
    click(menu->Pos + ImGui::GetStyle().WindowPadding +
          ImVec2(20, ImGui::GetTextLineHeightWithSpacing() * row));
  };
  select(GraphLayoutAlgorithm::original);
  EXPECT_EQ(ui->layoutAlgorithm(), GraphLayoutAlgorithm::original);
  EXPECT_EQ(GraphDebugUITestAccess::compiledAlgorithm(*workspace),
            GraphLayoutAlgorithm::compact);
  ed::SetCurrentEditor(compiledEditor);
  EXPECT_EQ(ed::GetNodePosition(compiledNode).x, custom.x);
  ed::SetCurrentEditor(editor);
  auto sourceNode = find("imvk.make_image");
  auto sourcePosition = ed::GetNodePosition(Access::node(*ui, sourceNode));
  EXPECT_FLOAT_EQ(std::fmod(sourcePosition.x, 420.F), 0);
  GraphDebugUITestAccess::compiledTab(*workspace);
  settle();
  select(GraphLayoutAlgorithm::original);
  EXPECT_EQ(GraphDebugUITestAccess::compiledAlgorithm(*workspace),
            GraphLayoutAlgorithm::original);
  ed::SetCurrentEditor(compiledEditor);
  EXPECT_NE(ed::GetNodePosition(compiledNode).x, custom.x);
  ed::SetCurrentEditor(editor);
  EXPECT_EQ(ed::GetNodePosition(Access::node(*ui, sourceNode)).x,
            sourcePosition.x);
  GraphDebugUITestAccess::graphTab(*workspace, 0);
  settle();
  select(GraphLayoutAlgorithm::compact);
  EXPECT_EQ(ui->layoutAlgorithm(), GraphLayoutAlgorithm::compact);
  EXPECT_EQ(GraphDebugUITestAccess::compiledAlgorithm(*workspace),
            GraphLayoutAlgorithm::original);
  select(GraphLayoutAlgorithm::original);
  // Imports replace the source UI, and materialization replaces ImGui state.
  ui = std::make_unique<GraphEditorUI>(*draft, choices);
  ImGui::DestroyContext(imgui);
  initImGui();
  settle();
  EXPECT_EQ(ui->layoutAlgorithm(), GraphLayoutAlgorithm::original);
  EXPECT_EQ(GraphDebugUITestAccess::compiledAlgorithm(*workspace),
            GraphLayoutAlgorithm::original);
  workspace->setCompilation(graph::debug::inspect(compiled->module()));
  GraphDebugUITestAccess::compiledTab(*workspace);
  settle();
  EXPECT_EQ(GraphDebugUITestAccess::compiledAlgorithm(*workspace),
            GraphLayoutAlgorithm::original);
  GraphDebugUITestAccess::graphTab(*workspace, 2);
  captureText = true;
  settle();
  EXPECT_EQ(renderedText.find("Compact"), std::string::npos);
  EXPECT_EQ(edits, 0u);
}
TEST_F(GraphEditorUIFrame,
       CompactUntangleUsesMeasuredBoundsAndPreservesPositions) {
  ui->untangle();
  settle();
  std::map<EditorID, ImVec2> positions;
  ed::SetCurrentEditor(editor);
  for (const auto &node : draft->nodes()) {
    auto position = ed::GetNodePosition(Access::node(*ui, node.id));
    auto size = ed::GetNodeSize(Access::node(*ui, node.id));
    for (const auto &[id, other] : positions) {
      auto otherSize = ed::GetNodeSize(Access::node(*ui, id));
      EXPECT_TRUE(position.x + size.x <= other.x ||
                  other.x + otherSize.x <= position.x ||
                  position.y + size.y <= other.y ||
                  other.y + otherSize.y <= position.y);
    }
    positions.emplace(node.id, position);
  }
  auto selected = find("imvk.make_image");
  position(selected, {12345, 6789});
  ui->fit();
  settle();
  ed::SetCurrentEditor(editor);
  for (const auto &[id, previous] : positions) {
    auto actual = ed::GetNodePosition(Access::node(*ui, id));
    EXPECT_EQ(actual.x, id == selected ? 12345 : previous.x);
    EXPECT_EQ(actual.y, id == selected ? 6789 : previous.y);
  }
  EXPECT_EQ(edits, 0u);
}
struct GraphSourceFiles {
  std::filesystem::path directory =
      std::filesystem::current_path() / ".plan" /
      ("graph-source-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  GraphSourceFiles() { std::filesystem::create_directories(directory); }
  ~GraphSourceFiles() {
    std::error_code error;
    std::filesystem::remove_all(directory, error);
  }
};
TEST_F(GraphEditorUIFrame, SourceFilesRoundTripUnappliedDraftEdits) {
  GraphSourceFiles files;
  auto file = files.directory / "graph.mlir";
  auto added = draft->append(*source.integer(123).getDefiningOp());
  exportGraphSource(file, *draft);
  auto imported = importGraphSource(file, context);
  ASSERT_EQ(imported.nodes().size(), draft->nodes().size());
  ASSERT_NE(imported.find(added), nullptr);
  EXPECT_EQ(imported.find(added)->attributes.get("value"),
            draft->find(added)->attributes.get("value"));
  EXPECT_TRUE(mlir::succeeded(imported.commit()));
  EXPECT_THROW(
      exportGraphSource(files.directory / "missing" / "graph.mlir", *draft),
      GraphSourceError);
}
TEST_F(GraphEditorUIFrame, InvalidExportPreservesExistingFile) {
  GraphSourceFiles files;
  auto file = files.directory / "graph.mlir";
  std::ofstream(file) << "original contents";
  draft->disconnect(find("imvk.make_image"), 0);
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_THROW(exportGraphSource(file, *draft), GraphSourceError);
  std::ifstream input(file);
  std::string contents{std::istreambuf_iterator<char>(input), {}};
  EXPECT_EQ(contents, "original contents");
}
TEST_F(GraphEditorUIFrame, InvalidImportPreservesCurrentDraft) {
  GraphSourceFiles files;
  auto file = files.directory / "invalid.mlir";
  auto count = draft->nodes().size();
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  for (auto contents : {"not MLIR", "module {}"}) {
    std::ofstream(file) << contents;
    EXPECT_THROW(*draft = importGraphSource(file, context), GraphSourceError);
    EXPECT_EQ(draft->nodes().size(), count);
    EXPECT_TRUE(mlir::succeeded(draft->commit()));
  }
  EXPECT_THROW(importGraphSource(files.directory / "missing.mlir", context),
               GraphSourceError);
}
TEST_F(GraphEditorUIFrame, CompiledPinsUseSemanticLabelsIconsAndOppositeEdges) {
  using DebugAccess = GraphDebugUITestAccess;
  workspace = std::make_unique<GraphDebugUI>();
  auto committed = draft->commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  auto compiled = graph::compile(**committed);
  ASSERT_TRUE(mlir::succeeded(compiled));
  workspace->setCompilation(graph::debug::inspect(compiled->module()));
  DebugAccess::compiledTab(*workspace);
  size = {2400, 1500};
  settle();
  auto &model = DebugAccess::compiled(*workspace);
  size_t image = model.nodes.size(), format = model.nodes.size();
  for (size_t i = 0; i < model.nodes.size(); ++i) {
    if (model.nodes[i].operation == "imvk.make_image")
      image = i;
    if (model.nodes[i].operation == "imvk.format")
      format = i;
    DebugAccess::position(*workspace, i, {-10000, -10000});
  }
  ASSERT_LT(image, model.nodes.size());
  ASSERT_LT(format, model.nodes.size());
  EXPECT_EQ(model.nodes[image].inputs[0].label, "Extent");
  EXPECT_EQ(model.nodes[image].inputs[1].label, "Format");
  EXPECT_EQ(model.nodes[image].inputs[2].label, "Layers");
  EXPECT_EQ(model.nodes[image].inputs[3].label, "Mips");
  EXPECT_EQ(model.nodes[image].inputs[4].label, "Image kind");
  EXPECT_EQ(model.nodes[format].outputs[0].label, "Format");
  EXPECT_EQ(model.nodes[image].outputs[0].label,
            "Image [S" +
                std::to_string(*model.nodes[image].outputs[0].storage) + "]");
  auto &compiledCanvas = *reinterpret_cast<detail::EditorContext *>(
      DebugAccess::editor(*workspace));
  auto checkIcon = [&](auto *pin, const graph::debug::Pin &description,
                       bool output) {
    ImRect icon = pin->m_Bounds;
    if (output)
      icon.Min.x = icon.Max.x - ImGui::GetTextLineHeight();
    else
      icon.Max.x = icon.Min.x + ImGui::GetTextLineHeight();
    icon.Min = compiledCanvas.ToScreen(icon.Min);
    icon.Max = compiledCanvas.ToScreen(icon.Max);
    auto color = pinIconStyle(description.kind).color;
    unsigned colored = 0;
    for (auto *window : GImGui->Windows)
      if (window->Active)
        for (const auto &vertex : window->DrawList->VtxBuffer)
          colored += icon.Contains(vertex.pos) && vertex.col == color;
    EXPECT_GT(colored, 0u);
    EXPECT_EQ(description.label.find(description.type), std::string::npos);
  };
  captureText = true;
  float previousScale = 0;
  for (float wheel : {0.0F, -2.0F, 4.0F}) {
    hover({1600, 500});
    ImGui::GetIO().AddMouseWheelEvent(0, wheel);
    settle(30);
    DebugAccess::position(*workspace, image,
                          compiledCanvas.ToCanvas({1000, 180}));
    DebugAccess::position(*workspace, format,
                          compiledCanvas.ToCanvas({1000, 800}));
    settle();
    if (wheel)
      EXPECT_NE(compiledCanvas.GetView().Scale, previousScale);
    previousScale = compiledCanvas.GetView().Scale;
    for (auto index : {image, format}) {
      auto bounds =
          compiledCanvas.FindNode(DebugAccess::node(*workspace, index))
              ->m_Bounds;
      const auto &node = model.nodes[index];
      for (size_t p = 0; p < node.inputs.size(); ++p) {
        auto *pin = compiledCanvas.FindPin(
            DebugAccess::pin(*workspace, index, false, p));
        EXPECT_NEAR(pin->m_Bounds.Min.x, bounds.Min.x + 8, 1);
        EXPECT_NEAR(pin->m_Pivot.GetWidth(), 0, .01);
        EXPECT_NEAR(pin->m_Pivot.GetCenter().x, pin->m_Bounds.Min.x, .01);
        checkIcon(pin, node.inputs[p], false);
      }
      for (size_t p = 0; p < node.outputs.size(); ++p) {
        auto *pin = compiledCanvas.FindPin(
            DebugAccess::pin(*workspace, index, true, p));
        EXPECT_NEAR(pin->m_Bounds.Max.x, bounds.Max.x - 8, 1);
        EXPECT_NEAR(pin->m_Pivot.GetWidth(), 0, .01);
        EXPECT_NEAR(pin->m_Pivot.GetCenter().x, pin->m_Bounds.Max.x, .01);
        if (p < node.inputs.size()) {
          auto *input = compiledCanvas.FindPin(
              DebugAccess::pin(*workspace, index, false, p));
          EXPECT_NEAR(input->m_Bounds.Min.y, pin->m_Bounds.Min.y, 1);
          EXPECT_LT(input->m_Bounds.Max.x, pin->m_Bounds.Min.x);
        }
        checkIcon(pin, node.outputs[p], true);
      }
    }
    auto *pin =
        compiledCanvas.FindPin(DebugAccess::pin(*workspace, image, false, 0));
    hover(compiledCanvas.ToScreen(pin->m_Pivot.GetCenter()) + ImVec2(3, 0));
    ed::SetCurrentEditor(DebugAccess::editor(*workspace));
    EXPECT_EQ(ed::GetHoveredPin(),
              DebugAccess::pin(*workspace, image, false, 0));
    EXPECT_NE(renderedText.find("Type: vector<3xi32>"), std::string::npos);
  }
  EXPECT_EQ(edits, 0u);
  ed::SetCurrentEditor(editor);
}
TEST_F(GraphEditorUIFrame,
       BarrierPinTooltipsUseSemanticLayoutsAndAccessScopes) {
  ir::GraphBuilder source(context);
  auto image = source.makeImage(source.extent({16, 8, 1}), source.format(37));
  auto value =
      source.barrier(image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
  auto operation = value.getDefiningOp<ir::BarrierOp>();
  mlir::Builder builder(&context);
  operation.setSourceScopesAttr(builder.getArrayAttr({ir::ImageAccessAttr::get(
      &context, VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, 0,
      VK_IMAGE_LAYOUT_UNDEFINED)}));
  operation.setDestinationScopesAttr(builder.getArrayAttr(
      {ir::ImageAccessAttr::get(&context, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_ACCESS_SHADER_READ_BIT, 0,
                                VK_IMAGE_LAYOUT_GENERAL)}));
  auto id = draft->append(*operation);
  position(id, {100, 100});
  captureText = true;
  for (bool output : {false, true}) {
    hover(pinPoint(id, output));
    EXPECT_NE(renderedText.find(output ? "VK_IMAGE_LAYOUT_GENERAL"
                                       : "VK_IMAGE_LAYOUT_UNDEFINED"),
              std::string::npos);
    EXPECT_NE(renderedText.find(output ? "COMPUTE_SHADER" : "TRANSFER"),
              std::string::npos);
    EXPECT_NE(renderedText.find(output ? "SHADER_READ" : "TRANSFER_READ"),
              std::string::npos);
    if (!output)
      EXPECT_NE(renderedText.find("TRANSFER_WRITE"), std::string::npos);
    EXPECT_NE(renderedText.find("Type: !imvk.image"), std::string::npos);
  }
  auto *node = draft->find(id);
  node->attributes.erase("source_scopes");
  node->attributes.erase("destination_scopes");
  hover(pinPoint(id, false));
  EXPECT_NE(renderedText.find("resolved during compilation"),
            std::string::npos);
  EXPECT_EQ(edits, 0u);
}
TEST_F(GraphEditorUIFrame, BarrierLayoutChoicesStayOnScreenAfterPanAndZoom) {
  auto image = *source.entry().getOps<ir::MakeImageOp>().begin();
  auto value =
      source.barrier(image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
  auto id = draft->append(*value.getDefiningOp());
  position(id, {100, 100});
  captureText = true;
  for (float wheel : {0.0F, -2.0F, 4.0F}) {
    panZoom(wheel);
    position(id, internal().ToCanvas({100, 100}));
    click(Access::trigger(*ui, id).GetCenter());
    auto *menu = popup();
    ASSERT_NE(menu, nullptr);
    EXPECT_GE(menu->Pos.x, 0);
    EXPECT_GE(menu->Pos.y, 0);
    EXPECT_LE(menu->Pos.x + menu->Size.x, size.x);
    EXPECT_LE(menu->Pos.y + menu->Size.y, size.y);
    EXPECT_NE(renderedText.find("VK_IMAGE_LAYOUT_GENERAL"), std::string::npos);
    auto target = menu->Pos + ImGui::GetStyle().WindowPadding +
                  ImVec2(50, ImGui::GetTextLineHeightWithSpacing() * 1.5F);
    click(target);
    auto *node = draft->find(id);
    EXPECT_EQ(mlir::cast<mlir::DenseI32ArrayAttr>(
                  node->attributes.get("old_layouts"))[0],
              VK_IMAGE_LAYOUT_GENERAL);
    EXPECT_EQ(mlir::cast<mlir::DenseI32ArrayAttr>(
                  node->attributes.get("new_layouts"))[0],
              VK_IMAGE_LAYOUT_GENERAL);
    node->attributes.set("old_layouts", source.builder().getDenseI32ArrayAttr(
                                            {VK_IMAGE_LAYOUT_UNDEFINED}));
    settle();
  }
  EXPECT_EQ(edits, 3u);
}
TEST_F(GraphEditorUIFrame, RapidBarrierPinSwitchKeepsTooltipFrameStable) {
  auto image = *source.entry().getOps<ir::MakeImageOp>().begin();
  auto value =
      source.barrier(image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
  auto operation = value.getDefiningOp<ir::BarrierOp>();
  operation.setSourceScopesAttr(
      source.builder().getArrayAttr({ir::ImageAccessAttr::get(
          &context, 0x1ffff, 0x1ffff, 0, VK_IMAGE_LAYOUT_UNDEFINED)}));
  operation.setDestinationScopesAttr(source.builder().getArrayAttr(
      {ir::ImageAccessAttr::get(&context, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_ACCESS_SHADER_READ_BIT, 0,
                                VK_IMAGE_LAYOUT_GENERAL)}));
  auto id = draft->append(*operation);
  position(id, {100, 400});
  hover(pinPoint(id, false));
  for (unsigned i = 0; i < 4; ++i) {
    expectStableTooltipSwitch(pinPoint(id, true));
    expectStableTooltipSwitch(pinPoint(id, false));
  }
}

TEST_F(GraphEditorUIFrame, LabelledTitleTooltipUsesScreenSpaceAfterPanAndZoom) {
  auto image = find("imvk.make_image");
  draft->find(image)->attributes.set(
      "imvk.editor_label", mlir::StringAttr::get(&context, "Gallery output"));
  captureText = true;
  for (float wheel : {0.0F, -2.0F, 4.0F}) {
    panZoom(wheel);
    position(image, internal().ToCanvas({size.x - 450, size.y - 350}));
    hover(body(image));
    EXPECT_NE(renderedText.find("imvk.make_image"), std::string::npos);
    bool found = false;
    for (auto *window : GImGui->Windows)
      if (window->Active && !window->Hidden &&
          (window->Flags & ImGuiWindowFlags_Tooltip)) {
        found = true;
        EXPECT_GE(window->Pos.x, 0);
        EXPECT_GE(window->Pos.y, 0);
        EXPECT_LE(window->Pos.x + window->Size.x, size.x);
        EXPECT_LE(window->Pos.y + window->Size.y, size.y);
        // The tooltip follows the screen-space pointer, not canvas origin.
        EXPECT_LT(std::abs(window->Pos.x - ImGui::GetIO().MousePos.x), 250);
        EXPECT_LT(std::abs(window->Pos.y - ImGui::GetIO().MousePos.y), 100);
      }
    EXPECT_TRUE(found);
    expectStableTooltipSwitch(pinPoint(image, false));
    expectStableTooltipSwitch(body(image));
  }
}

TEST_F(GraphEditorUIFrame,
       RapidCompiledBarrierPinSwitchKeepsTooltipFrameStable) {
  using DebugAccess = GraphDebugUITestAccess;
  workspace = std::make_unique<GraphDebugUI>();
  graph::debug::Compilation compilation;
  graph::debug::Node barrier;
  barrier.operation = "imvk.barrier";
  barrier.kind = graph::debug::NodeKind::barrier;
  graph::debug::Pin input, output;
  input.label = output.label = "Image";
  input.type = output.type = "!imvk.image";
  input.kind = output.kind = graph::debug::ValueKind::image;
  input.layout = VK_IMAGE_LAYOUT_UNDEFINED;
  input.scope = ir::ImageAccess{0x1ffff, 0x1ffff, 0, *input.layout};
  output.layout = VK_IMAGE_LAYOUT_GENERAL;
  output.scope = ir::ImageAccess{VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_ACCESS_SHADER_READ_BIT, 0, *output.layout};
  barrier.inputs.push_back(input);
  barrier.outputs.push_back(output);
  compilation.nodes.push_back(barrier);
  workspace->setCompilation(std::move(compilation));
  DebugAccess::compiledTab(*workspace);
  size = {2400, 1500};
  settle();
  auto &canvas = *reinterpret_cast<detail::EditorContext *>(
      DebugAccess::editor(*workspace));
  DebugAccess::position(*workspace, 0, canvas.ToCanvas({1000, 180}));
  settle();
  auto point = [&](bool output) {
    auto *pin = canvas.FindPin(DebugAccess::pin(*workspace, 0, output, 0));
    return canvas.ToScreen(pin->m_Pivot.GetCenter()) +
           ImVec2(output ? -3 : 3, 0);
  };
  hover(point(false));
  for (unsigned i = 0; i < 4; ++i) {
    expectStableTooltipSwitch(point(true));
    expectStableTooltipSwitch(point(false));
  }
}
} // namespace
} // namespace imvk::utils
