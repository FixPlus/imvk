#include "IMVKGraphEditor.hpp"
#include "imvk/graph/Workloads.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/IR/Draft.hpp"
#include "imvk/graph/Transforms/Storage.hpp"
#include <imgui_node_editor.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/Diagnostics.h>
#include <vulkan/vk_enum_string_helper.h>
#include <vulkan/vulkan_format_traits.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstring>
#include <map>
#include <set>
#include <sstream>
#include <tuple>

namespace ed = ax::NodeEditor;
namespace imvk::examples {
namespace {
using ir::editor::DraftNode;
using ir::editor::DraftPin;
using ir::editor::EditorID;
struct EditorDeleter {
  void operator()(ed::EditorContext *editor) const {
    ed::DestroyEditor(editor);
  }
};
using Editor = std::unique_ptr<ed::EditorContext, EditorDeleter>;
Editor makeEditor() {
  ed::Config config;
  config.SettingsFile = nullptr;
  return Editor(ed::CreateEditor(&config));
}
std::string text(mlir::ModuleOp module) {
  std::string result;
  llvm::raw_string_ostream stream(result);
  module.print(stream);
  return result;
}
std::string typeName(mlir::Type type) {
  std::string result;
  llvm::raw_string_ostream stream(result);
  type.print(stream);
  return result;
}
ir::ExternOp declaration(mlir::ModuleOp module, llvm::StringRef name,
                         const ir::WorkloadContract &contract) {
  if (auto existing = module.lookupSymbol<ir::ExternOp>(name)) {
    auto current = ir::readContract(existing);
    if (mlir::succeeded(current) && *current == contract)
      return existing;
    throw std::runtime_error("incompatible editor workload declaration: @" +
                             name.str());
  }
  if (module.lookupSymbol(name))
    throw std::runtime_error("editor workload name is already in use: @" +
                             name.str());
  ir::GraphBuilder prototype(*module.getContext());
  auto created = prototype.declareWorkload(name, contract);
  if (mlir::failed(created))
    throw std::runtime_error("invalid editor workload: @" + name.str());
  auto *copy = (*created)->clone();
  module.getBody()->push_front(copy);
  return mlir::cast<ir::ExternOp>(copy);
}
mlir::Operation *call(mlir::OpBuilder &builder, mlir::Location location,
                      ir::ExternOp external, mlir::ValueRange operands) {
  auto contract = ir::readContract(external);
  if (mlir::failed(contract))
    throw std::runtime_error("invalid editor workload contract");
  llvm::StringRef operation;
  switch (contract->kind) {
  case ir::WorkloadKind::host:
    operation = ir::HostCallOp::getOperationName();
    break;
  case ir::WorkloadKind::render:
    operation = ir::RenderPassOp::getOperationName();
    break;
  case ir::WorkloadKind::compute:
    operation = ir::ComputePassOp::getOperationName();
    break;
  case ir::WorkloadKind::command:
    operation = ir::CommandCallOp::getOperationName();
    break;
  }
  mlir::OperationState state(location, operation);
  state.addOperands(operands);
  state.addTypes(external.getFunctionType().getResults());
  state.addAttribute("callee",
                     mlir::FlatSymbolRefAttr::get(external.getSymNameAttr()));
  return builder.create(state);
}
} // namespace

struct GraphEditor::Impl {
  struct PinKey {
    EditorID node;
    bool output;
    unsigned index;
    auto operator<=>(const PinKey &) const = default;
  };
  const MaterializationEnvironment &environment;
  ir::editor::GraphDraft draft;
  graph::WorkloadRegistry registry;
  std::map<std::string, ir::WorkloadContract> choices;
  graph::Scene guiPreview, guiEmpty;
  Editor editor = makeEditor();
  std::unique_ptr<graph::MaterializationContext> active, candidate;
  std::string diagnostics, sourceText, finalText, pendingSource, pendingFinal;
  std::map<PinKey, uintptr_t> pins;
  std::map<uintptr_t, PinKey> reversePins;
  uintptr_t nextPin = 1;
  std::set<EditorID> positioned;
  std::map<EditorID, std::array<char, 128>> formatFilters;
  bool dirty = false, requested = false, showOriginal = false,
       activeOriginal = false;
  bool candidateOriginal = false, switchKeyDown = false, showSource = false,
       showFinal = false;
  bool linearPreview = true;
  bool navigate = true;
  VkImageUsageFlags activeUsage, savedUsage;
  std::optional<std::pair<EditorID, DraftPin>> validationDisconnected;
  unsigned validationPromotions = 0;
  unsigned validationFailures = 0;
  uint64_t revision = 0, candidateRevision = 0;
  bool injectFailure = false;
  std::optional<ir::WorkloadContract> validationSceneContract;
  std::optional<std::pair<EditorID, mlir::FlatSymbolRefAttr>> validationScene;
  void changed() {
    dirty = true;
    ++revision;
  }

  Impl(const MaterializationEnvironment &env, mlir::ModuleOp source,
       const SceneTable &scenes, const ComputeContextTable &computes)
      : environment(env), draft(source),
        activeUsage(env.engine().swapchainUsage()), savedUsage(activeUsage) {
    auto gui = [this](GraphScene &scene, const Frame &) { onGui(scene); };
    guiPreview = GraphScene::get(gui);
    guiEmpty = GraphScene::get(gui, false);
    registry.setScene("scene.graph_gui", guiPreview);
    registry.setScene("scene.graph_gui_empty", guiEmpty);
    registry.setHostFormat("surface.format", [this] {
      return static_cast<uint32_t>(environment.engine()
                                       .swapchain()
                                       .get()
                                       .images()
                                       .front()
                                       .fullInfo()
                                       .format);
    });
    registry.setCommand("editor.validation.failure", {},
                        [](const auto &, auto) -> graph::MatNode {
                          return [](auto &, const auto &) {
                            throw std::runtime_error(
                                "editor validation callback failure");
                          };
                        });
    choices.emplace(
        "surface.format",
        ir::WorkloadContract{
            ir::WorkloadKind::host, ir::HostResultKind::format, {}, {}});
    for (auto &[name, scene] : scenes) {
      auto symbol = "scene." + name;
      registry.setScene(symbol, scene);
      choices.emplace(symbol, graph::sceneContract(scene));
      if (!validationSceneContract) {
        validationSceneContract = graph::sceneContract(scene);
        registry.setScene("editor.validation.scene", scene);
      }
    }
    for (auto &[name, compute] : computes) {
      auto symbol = "compute." + name;
      registry.setCompute(symbol, compute);
      choices.emplace(symbol, graph::computeContract(compute));
    }
    prepare();
    if (!candidate)
      throw std::runtime_error(diagnostics);
  }
  uintptr_t pin(EditorID node, bool output, unsigned index) {
    PinKey key{node, output, index};
    auto [found, inserted] = pins.try_emplace(key, nextPin);
    if (inserted) {
      reversePins.emplace(nextPin, key);
      ++nextPin;
    }
    return found->second;
  }
  void injectGui(mlir::ModuleOp module) {
    auto entry = module.lookupSymbol<mlir::func::FuncOp>(draft.entryName());
    auto returned = mlir::cast<mlir::func::ReturnOp>(
        entry.getBody().front().getTerminator());
    ir::PresentOp present;
    for (auto operation : entry.getOps<ir::PresentOp>())
      present = operation;
    mlir::Value preview = present                     ? present.getImage()
                          : returned.getNumOperands() ? returned.getOperand(0)
                                                      : mlir::Value{};
    auto &scene = preview ? guiPreview : guiEmpty;
    auto external = declaration(
        module, preview ? "scene.graph_gui" : "scene.graph_gui_empty",
        graph::sceneContract(scene));
    auto formatSource = declaration(
        module, "surface.format",
        {ir::WorkloadKind::host, ir::HostResultKind::format, {}, {}});
    mlir::OpBuilder builder(module.getContext());
    builder.setInsertionPoint(present ? present.getOperation()
                                      : returned.getOperation());
    auto location = present ? present.getLoc() : returned.getLoc();
    auto components = builder.create<ir::ScreenExtentOp>(
        location, mlir::VectorType::get({3}, builder.getI32Type()));
    auto kind = builder.create<mlir::arith::ConstantIntOp>(location, 2, 32);
    auto one = builder.create<mlir::arith::ConstantIntOp>(location, 1, 64);
    auto format = call(builder, location, formatSource, {})->getResult(0);
    auto screen = builder.create<ir::MakeImageOp>(
        location, ir::ImageType::get(module.getContext()), components, format,
        one, one, kind);
    auto compatible = builder.create<ir::AssumeCompatibleFormatOp>(
        location, screen.getType(), screen);
    if (injectFailure) {
      auto failure = declaration(module, "editor.validation.failure", {});
      call(builder, location, failure, {});
    }
    llvm::SmallVector<mlir::Value> operands{compatible};
    if (preview)
      operands.push_back(preview);
    auto result = call(builder, location, external, operands)->getResult(0);
    auto shown = builder.create<ir::AssumeCompatibleFormatOp>(
        location, result.getType(), result);
    if (present)
      present->setOperand(0, shown);
    else
      builder.create<ir::PresentOp>(location, shown);
  }
  void prepare() {
    requested = false;
    diagnostics.clear();
    savedUsage = environment.engine().swapchainUsage();
    mlir::ScopedDiagnosticHandler handler(
        draft.context(), [&](mlir::Diagnostic &diagnostic) {
          llvm::raw_string_ostream stream(diagnostics);
          diagnostic.print(stream);
          stream << '\n';
          return mlir::success();
        });
    try {
      auto source = draft.commit();
      if (mlir::failed(source)) {
        showOriginal = activeOriginal;
        return;
      }
      pendingSource = text(**source);
      if (!showOriginal)
        injectGui(**source);
      auto next = std::make_unique<graph::MaterializationContext>(
          environment, **source, registry);
      pendingFinal = text(next->compiledModule().module());
      candidate = std::move(next);
      candidateOriginal = showOriginal;
      candidateRevision = revision;
      injectFailure = false;
    } catch (const std::exception &error) {
      diagnostics += error.what();
      environment.engine().setSwapchainUsage(savedUsage);
      showOriginal = activeOriginal;
    }
  }
  void onRecord(vkw::BufferRecorder &commands, const Frame &frame) {
    bool key =
        glfwGetKey(environment.window().rawHandle(), GLFW_KEY_F1) == GLFW_PRESS;
    if (key && !switchKeyDown) {
      showOriginal = !showOriginal;
      requested = true;
    }
    switchKeyDown = key;
    if (candidate) {
      try {
        candidate->run(commands, frame);
      } catch (const std::exception &error) {
        candidate.reset();
        environment.engine().setSwapchainUsage(activeUsage);
        diagnostics = error.what();
        ++validationFailures;
        showOriginal = activeOriginal;
        if (!active)
          throw;
        throw RecordingCancelled(diagnostics);
      }
      active = std::move(candidate);
      activeOriginal = candidateOriginal;
      activeUsage = environment.engine().swapchainUsage();
      sourceText = std::move(pendingSource);
      finalText = std::move(pendingFinal);
      dirty = revision != candidateRevision;
      ++validationPromotions;
    } else
      active->run(commands, frame);
    // Swapchain usage is applied on the next acquire, after this frame records.
    if (requested)
      prepare();
  }
  bool widget(DraftNode &node) {
    mlir::Builder builder(draft.context());
    ImGui::SetNextItemWidth(260);
    if (node.is<mlir::arith::ConstantOp>()) {
      auto attribute = node.attributes.get("value");
      if (auto integer = mlir::dyn_cast<mlir::IntegerAttr>(attribute)) {
        uint64_t value = integer.getValue().getZExtValue();
        if (ImGui::InputScalar("Value", ImGuiDataType_U64, &value)) {
          node.attributes.set("value",
                              builder.getIntegerAttr(integer.getType(), value));
          return true;
        }
      } else if (auto extent =
                     mlir::dyn_cast<mlir::DenseIntElementsAttr>(attribute)) {
        std::array<uint32_t, 3> values;
        for (auto [i, component] :
             llvm::enumerate(extent.getValues<llvm::APInt>()))
          values[i] = static_cast<uint32_t>(component.getZExtValue());
        if (ImGui::InputScalarN("Extent", ImGuiDataType_U32, values.data(),
                                3)) {
          node.attributes.set(
              "value", mlir::DenseIntElementsAttr::get(
                           extent.getType(), llvm::ArrayRef<uint32_t>(values)));
          return true;
        }
      }
    } else if (node.is<ir::FormatConstantOp>()) {
      auto current =
          mlir::cast<ir::FormatAttr>(node.attributes.get("value")).getValue();
      bool changed = false;
      if (ImGui::BeginCombo("Format",
                            string_VkFormat(static_cast<VkFormat>(current)))) {
        auto &filter = formatFilters[node.id];
        ImGui::InputText("Filter", filter.data(), filter.size());
        for (auto format : vk::getAllFormats()) {
          auto value = static_cast<uint32_t>(format);
          if (!ir::isSupportedFormat(value))
            continue;
          auto name = string_VkFormat(static_cast<VkFormat>(value));
          if (*filter.data() && !std::strstr(name, filter.data()))
            continue;
          if (ImGui::Selectable(name, value == current)) {
            node.attributes.set("value",
                                ir::FormatAttr::get(draft.context(), value));
            changed = true;
          }
        }
        ImGui::EndCombo();
      }
      return changed;
    } else if (auto symbol = mlir::dyn_cast_or_null<mlir::FlatSymbolRefAttr>(
                   node.attributes.get("callee"))) {
      auto current = draft.contract(symbol.getValue());
      bool changed = false;
      if (ImGui::BeginCombo("Workload", symbol.getValue().str().c_str())) {
        for (auto &[name, contract] : choices)
          if (mlir::succeeded(current) && contract == *current &&
              ImGui::Selectable(name.c_str(), symbol.getValue() == name)) {
            node.attributes.set(
                "callee", mlir::FlatSymbolRefAttr::get(draft.context(), name));
            changed = true;
          }
        ImGui::EndCombo();
      }
      return changed;
    } else if (node.is<ir::BarrierOp>()) {
      bool changed = false;
      for (auto name : {"old_layout", "new_layout"}) {
        auto value = static_cast<uint32_t>(
            mlir::cast<mlir::IntegerAttr>(node.attributes.get(name)).getInt());
        ImGui::SetNextItemWidth(150);
        if (ImGui::InputScalar(name, ImGuiDataType_U32, &value)) {
          node.attributes.set(name, builder.getI32IntegerAttr(value));
          changed = true;
        }
      }
      return changed;
    }
    return false;
  }
  void drawNode(const DraftNode &node) {
    ed::BeginNode(ed::NodeId(node.id));
    ImGui::PushID(std::to_string(node.id).c_str());
    ImGui::Text("%s  #%llu", node.operation.c_str(),
                static_cast<unsigned long long>(node.id));
    ImGui::Dummy(ImVec2(300, 3));
    if (widget(*draft.find(node.id))) {
      changed();
      diagnostics.clear();
    }
    for (unsigned index = 0;
         index != (std::max)(node.inputs.size(), node.resultTypes.size());
         ++index) {
      if (index < node.inputs.size()) {
        ed::BeginPin(ed::PinId(pin(node.id, false, index)), ed::PinKind::Input);
        ed::PinPivotAlignment(ImVec2(0, 0.5F));
        auto name = typeName(node.operandTypes[index]);
        ImGui::Text("%s %u: %s", node.inputs[index] ? "+" : "o", index,
                    name.c_str());
        ed::EndPin();
      }
      if (index < node.resultTypes.size()) {
        if (index < node.inputs.size())
          ImGui::SameLine(180);
        ed::BeginPin(ed::PinId(pin(node.id, true, index)), ed::PinKind::Output);
        ed::PinPivotAlignment(ImVec2(1, 0.5F));
        ImGui::Text("%u: %s +", index,
                    typeName(node.resultTypes[index]).c_str());
        ed::EndPin();
      }
    }
    ImGui::PopID();
    ed::EndNode();
  }
  void layout() {
    std::map<EditorID, size_t> ranks;
    for (unsigned pass = 0; pass != draft.nodes().size(); ++pass)
      for (const auto &node : draft.nodes())
        for (const auto &input : node.inputs)
          if (input)
            ranks[node.id] =
                (std::min)(draft.nodes().size(),
                           (std::max)(ranks[node.id], ranks[input->node] + 1));
    std::map<size_t, float> lanes;
    for (const auto &node : draft.nodes()) {
      auto rank = ranks[node.id];
      if (positioned.insert(node.id).second)
        ed::SetNodePosition(
            ed::NodeId(node.id),
            ImVec2(static_cast<float>(rank * 420), lanes[rank]));
      lanes[rank] +=
          (std::max)(140.0F, ed::GetNodeSize(ed::NodeId(node.id)).y) + 35;
    }
    if (navigate) {
      ed::NavigateToContent(0);
      navigate = false;
    }
  }
  void links() {
    for (const auto &node : draft.nodes())
      for (auto [index, input] : llvm::enumerate(node.inputs))
        if (input)
          ed::Link(ed::LinkId(pin(node.id, false, index)),
                   ed::PinId(pin(input->node, true, input->result)),
                   ed::PinId(pin(node.id, false, index)));
    if (ed::BeginCreate()) {
      ed::PinId a, b;
      if (ed::QueryNewLink(&a, &b) && a && b) {
        auto first = reversePins.find(a.Get()),
             second = reversePins.find(b.Get());
        bool valid = first != reversePins.end() && second != reversePins.end();
        PinKey producer{}, consumer{};
        if (valid) {
          producer = first->second.output ? first->second : second->second;
          consumer = first->second.output ? second->second : first->second;
          auto *source = draft.find(producer.node),
               *target = draft.find(consumer.node);
          valid = source && target && producer.output && !consumer.output &&
                  producer.node != consumer.node &&
                  producer.index < source->resultTypes.size() &&
                  consumer.index < target->operandTypes.size() &&
                  source->resultTypes[producer.index] ==
                      target->operandTypes[consumer.index];
        }
        if (!valid)
          ed::RejectNewItem(ImVec4(1, 0.2F, 0.2F, 1), 2);
        else if (ed::AcceptNewItem()) {
          draft.connect(consumer.node, consumer.index,
                        {producer.node, producer.index});
          changed();
        }
      }
    }
    ed::EndCreate();
    if (ed::BeginDelete()) {
      ed::LinkId link;
      while (ed::QueryDeletedLink(&link))
        if (auto found = reversePins.find(link.Get());
            found != reversePins.end() && ed::AcceptDeletedItem()) {
          draft.disconnect(found->second.node, found->second.index);
          changed();
        }
      ed::NodeId id;
      while (ed::QueryDeletedNode(&id)) {
        auto *node = draft.find(id.Get());
        if (node && !node->terminator && ed::AcceptDeletedItem()) {
          draft.erase(id.Get());
          positioned.erase(id.Get());
          changed();
        } else
          ed::RejectDeletedItem();
      }
    }
    ed::EndDelete();
  }
  void createMenu() {
    ir::GraphBuilder prototype(*draft.context());
    auto extent = prototype.extent({16, 16, 1});
    auto format = prototype.format(VK_FORMAT_R8G8B8A8_UNORM);
    auto image = prototype.makeImage(extent, format);
    auto append = [&](mlir::Value value) {
      draft.append(*value.getDefiningOp());
      changed();
    };
    if (ImGui::MenuItem("Integer count"))
      append(prototype.integer(1));
    if (ImGui::MenuItem("Image kind"))
      append(prototype.kind(ir::ImageKind::twoD));
    if (ImGui::MenuItem("Extent"))
      append(extent.components);
    if (ImGui::MenuItem("Format"))
      append(format);
    if (ImGui::MenuItem("Screen extent"))
      append(prototype.screenExtent().components);
    if (ImGui::MenuItem("Half extent"))
      append(prototype.halfExtent(extent).components);
    if (ImGui::MenuItem("Make image"))
      append(image);
    if (ImGui::MenuItem("Clone image"))
      append(prototype.cloneImage(image));
    if (ImGui::MenuItem("Copy image"))
      append(prototype.copyImage(image, prototype.cloneImage(image)));
    if (ImGui::MenuItem("Resize image"))
      append(prototype.resizeImage(image, extent));
    if (ImGui::MenuItem("Convert format"))
      append(prototype.convertFormat(image, format));
    if (ImGui::MenuItem("Convert and resize"))
      append(prototype.convertResizeImage(image, extent, format));
    if (ImGui::MenuItem("Assume compatible format"))
      append(prototype.assumeCompatibleFormat(image));
    if (ImGui::MenuItem("Assume compatible extents"))
      append(prototype.assumeCompatibleExtents(image));
    if (ImGui::MenuItem("Barrier"))
      append(prototype.barrier(image, VK_IMAGE_LAYOUT_GENERAL,
                               VK_IMAGE_LAYOUT_GENERAL));
    if (ImGui::MenuItem("Present")) {
      prototype.present(image);
      auto operation = *prototype.entry().getOps<ir::PresentOp>().begin();
      draft.append(*operation.getOperation());
      changed();
    }
    if (ImGui::BeginMenu("Image metadata")) {
      if (ImGui::MenuItem("Extent"))
        append(prototype.imageExtent(image).components);
      if (ImGui::MenuItem("Kind"))
        append(prototype.imageExtent(image).kind);
      if (ImGui::MenuItem("Format"))
        append(prototype.builder().create<ir::ImageFormatOp>(
            prototype.location(), ir::FormatType::get(draft.context()), image));
      if (ImGui::MenuItem("Layers"))
        append(prototype.builder().create<ir::ImageLayersOp>(
            prototype.location(), prototype.builder().getI64Type(), image));
      if (ImGui::MenuItem("Mips"))
        append(prototype.builder().create<ir::ImageMipsOp>(
            prototype.location(), prototype.builder().getI64Type(), image));
      ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Named workload")) {
      for (auto &[name, contract] : choices)
        if (ImGui::MenuItem(name.c_str())) {
          auto external = prototype.declareWorkload(name, contract);
          if (mlir::failed(external) ||
              mlir::failed(draft.addDeclaration(*external)))
            continue;
          llvm::SmallVector<mlir::Value> inputs;
          for (size_t i = 0; i != contract.bindings.size(); ++i)
            inputs.push_back(prototype.makeImage(extent, format));
          auto result = prototype.call(*external, inputs);
          if (mlir::succeeded(result)) {
            auto *operation =
                &*std::prev(prototype.entry().getBody().front().end(), 2);
            draft.append(*operation);
            changed();
          }
        }
      ImGui::EndMenu();
    }
  }
  void onGui(GraphScene &scene) {
    ImGui::SetNextWindowSize(ImVec2(900, 600), ImGuiCond_FirstUseEver);
    ImGui::Begin("MLIR graph editor");
    ImGui::Text("fps %.2f | %zu operations", environment.window().clock().fps(),
                draft.nodes().size());
    ImGui::SameLine();
    if (ImGui::Button(dirty ? "Apply changes" : "Recompile"))
      requested = true;
    ImGui::SameLine();
    if (ImGui::Button("Untangle")) {
      positioned.clear();
      navigate = true;
    }
    ImGui::SameLine();
    ImGui::Checkbox("Source MLIR", &showSource);
    ImGui::SameLine();
    ImGui::Checkbox("Compiled MLIR", &showFinal);
    ImGui::TextDisabled("F1: switch between editor and original scene");
    if (!diagnostics.empty()) {
      ImGui::TextWrapped("%s", diagnostics.c_str());
      if (ImGui::Button("Focus diagnostic node")) {
        auto offset = diagnostics.find("editor.node.");
        if (offset != std::string::npos) {
          offset += std::string_view("editor.node.").size();
          EditorID id = 0;
          std::from_chars(diagnostics.data() + offset,
                          diagnostics.data() + diagnostics.size(), id);
          ed::SetCurrentEditor(editor.get());
          ed::ClearSelection();
          ed::SelectNode(ed::NodeId(id));
          ed::NavigateToSelection();
        }
      }
    }
    ed::SetCurrentEditor(editor.get());
    ed::Begin("MLIR graph", ImVec2(0, 0));
    for (const auto &node : draft.nodes())
      drawNode(node);
    links();
    layout();
    ed::Suspend();
    if (ed::ShowBackgroundContextMenu())
      ImGui::OpenPopup("Create operation");
    if (ImGui::BeginPopup("Create operation")) {
      createMenu();
      ImGui::EndPopup();
    }
    ed::Resume();
    ed::End();
    ed::SetCurrentEditor(nullptr);
    ImGui::End();
    ImGui::Begin("Scene preview");
    ImGui::Checkbox("Linear filtering", &linearPreview);
    if (scene.resultBuffer()) {
      GUI::setNoAlpha();
      if (linearPreview)
        GUI::filterLinear();
      ImGui::Image(scene.resultBuffer(), ImGui::GetContentRegionAvail());
      GUI::reset();
    } else
      ImGui::TextDisabled("No exported or presented image");
    ImGui::End();
    if (showSource) {
      ImGui::Begin("Last committed source MLIR", &showSource,
                   ImGuiWindowFlags_HorizontalScrollbar);
      ImGui::TextUnformatted(sourceText.c_str());
      ImGui::End();
    }
    if (showFinal) {
      ImGui::Begin("Compiled MLIR and resource plan", &showFinal,
                   ImGuiWindowFlags_HorizontalScrollbar);
      ImGui::TextUnformatted(finalText.c_str());
      ImGui::End();
    }
  }
  void validationEdit(unsigned step) {
    if (step == 0) {
      for (const auto &node : draft.nodes())
        if (node.is<ir::PresentOp>()) {
          validationDisconnected = std::pair{node.id, *node.inputs[0]};
          draft.disconnect(node.id, 0);
          requested = true;
          changed();
          return;
        }
      throw std::runtime_error("editor acceptance requires a presented graph");
    }
    if (step == 1) {
      if (diagnostics.empty() || !active)
        throw std::runtime_error(
            "disconnected edit did not preserve the active runtime");
      draft.connect(validationDisconnected->first, 0,
                    validationDisconnected->second);
      requested = true;
    } else if (step == 2) {
      injectFailure = true;
      requested = true;
    } else if (step == 3) {
      if (validationFailures != 1 || !active ||
          diagnostics.find("editor validation callback failure") ==
              std::string::npos)
        throw std::runtime_error(
            "failed candidate recording did not preserve the active runtime");
      showOriginal = true;
      requested = true;
    } else if (step == 4) {
      showOriginal = false;
      requested = true;
    } else if (step == 5) {
      if (!validationSceneContract)
        throw std::runtime_error(
            "editor acceptance requires an available scene");
      for (const auto &node : draft.nodes()) {
        if (!node.is<ir::RenderPassOp>())
          continue;
        auto original =
            mlir::cast<mlir::FlatSymbolRefAttr>(node.attributes.get("callee"));
        auto contract = draft.contract(original.getValue());
        if (mlir::failed(contract) || *contract != *validationSceneContract)
          continue;
        ir::GraphBuilder prototype(*draft.context());
        auto external = prototype.declareWorkload("editor.validation.scene",
                                                  *validationSceneContract);
        if (mlir::failed(external) ||
            mlir::failed(draft.addDeclaration(*external)))
          throw std::runtime_error(
              "editor acceptance scene declaration failed");
        validationScene = std::pair{node.id, original};
        draft.find(node.id)->attributes.set(
            "callee", mlir::FlatSymbolRefAttr::get(draft.context(),
                                                   "editor.validation.scene"));
        changed();
        requested = true;
        return;
      }
      throw std::runtime_error(
          "editor acceptance could not find a compatible scene");
    } else if (step == 6) {
      if (!validationScene || validationPromotions < 5 ||
          finalText.find("@editor.validation.scene") == std::string::npos)
        throw std::runtime_error(
            "compatible scene selection did not reach the active plan");
      draft.find(validationScene->first)
          ->attributes.set("callee", validationScene->second);
      changed();
      requested = true;
    } else if (step == 7 && (validationPromotions < 6 ||
                             validationFailures != 1 || !diagnostics.empty())) {
      throw std::runtime_error(
          "editor acceptance did not promote all valid plans");
    } else if (step == 7) {
      const auto &color = active->image("color")->info();
      const auto &texture = active->image("texture")->info();
      const auto &surface =
          environment.engine().swapchain().get().images().front().fullInfo();
      if (color.format != surface.format ||
          color.extent.width != surface.extent.width ||
          color.extent.height != surface.extent.height ||
          texture.format != VK_FORMAT_R8G8B8A8_UNORM)
        throw std::runtime_error(
            "named default graph outputs do not match their runtime metadata");
    }
  }
};

GraphEditor::GraphEditor(const MaterializationEnvironment &env,
                         mlir::OwningOpRef<mlir::ModuleOp> initial,
                         SceneTable scenes, ComputeContextTable computes)
    : m_impl(std::make_unique<Impl>(env, *initial, scenes, computes)) {}
GraphEditor::~GraphEditor() = default;
void GraphEditor::onRecord(vkw::BufferRecorder &commands, const Frame &frame) {
  m_impl->onRecord(commands, frame);
}
void GraphEditor::requestValidationEdit(unsigned step) {
  m_impl->validationEdit(step);
}
} // namespace imvk::examples

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
