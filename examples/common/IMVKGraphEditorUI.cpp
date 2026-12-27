#include "IMVKGraphEditorUI.hpp"
#include "imvk/graph/IR/Builders.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <stdexcept>
#include <vulkan/vk_enum_string_helper.h>
#include <vulkan/vulkan_format_traits.hpp>

namespace ed = ax::NodeEditor;
namespace imvk::examples {
using ir::editor::DraftNode;
using ir::editor::EditorID;
namespace {
bool isFormatConstant(const DraftNode &node) {
  return node.is<ir::FormatOp>() || node.is<ir::FormatExplicitOp>();
}
uint32_t formatValue(const DraftNode &node) {
  if (node.is<ir::FormatExplicitOp>())
    return *ir::formatFromName(
        mlir::cast<mlir::StringAttr>(node.attributes.get("value")).getValue());
  return mlir::cast<ir::FormatAttr>(node.attributes.get("value")).getValue();
}
std::string typeName(mlir::Type type) {
  std::string result;
  llvm::raw_string_ostream stream(result);
  type.print(stream);
  return result;
}
std::string bindingName(const ir::BindingContract &binding) {
  if (auto *attachment = std::get_if<ir::AttachmentContract>(&binding)) {
    switch (attachment->role) {
    case ir::AttachmentRole::color:
      return "Framebuffer";
    case ir::AttachmentRole::depth:
      return "Depth buffer";
    case ir::AttachmentRole::input:
      return "Input attachment";
    }
  } else if (auto *descriptor = std::get_if<ir::DescriptorContract>(&binding)) {
    switch (descriptor->kind) {
    case ir::DescriptorKind::sampledImage:
      return "Sampled image";
    case ir::DescriptorKind::combinedSampler:
      return "Combined image/sampler";
    case ir::DescriptorKind::storageImage:
      return "Storage image";
    }
  } else if (auto *command = std::get_if<ir::CommandContract>(&binding))
    return command->writable ? "Target" : "Source";
  return "Binding";
}
float iconSize() { return ImGui::GetTextLineHeight(); }
float pinWidth(const std::string &label) {
  return ImGui::CalcTextSize(label.c_str()).x +
         ImGui::GetStyle().ItemInnerSpacing.x + iconSize();
}
void drawPinIcon(mlir::Type type, bool connected, bool error = false) {
  const float size = iconSize();
  auto start = ImGui::GetCursorScreenPos();
  ImVec2 center{start.x + size * .5F, start.y + size * .5F};
  auto style = pinIconStyle(type);
  if (error)
    style.color = IM_COL32(255, 80, 80, 255);
  auto *draw = ImGui::GetWindowDrawList();
  auto fill = connected ? style.color : IM_COL32(32, 32, 32, 255);
  float radius = size * .36F;
  ImVec2 min{center.x - radius, center.y - radius};
  ImVec2 max{center.x + radius, center.y + radius};
  auto polygon = [&](const ImVec2 *points, int count) {
    draw->AddConvexPolyFilled(points, count, fill);
    draw->AddPolyline(points, count, style.color, 2.0F, ImDrawFlags_Closed);
  };
  switch (style.shape) {
  case PinIconShape::circle:
    draw->AddCircleFilled(center, radius, fill, 16);
    draw->AddCircle(center, radius, style.color, 16, 2);
    break;
  case PinIconShape::square:
  case PinIconShape::roundSquare: {
    float rounding = style.shape == PinIconShape::roundSquare ? size * .2F : 0;
    draw->AddRectFilled(min, max, fill, rounding);
    draw->AddRect(min, max, style.color, rounding, 2.0F, ImDrawFlags_None);
    break;
  }
  case PinIconShape::diamond: {
    ImVec2 points[] = {{center.x, min.y},
                       {max.x, center.y},
                       {center.x, max.y},
                       {min.x, center.y}};
    polygon(points, 4);
    break;
  }
  case PinIconShape::triangle: {
    ImVec2 points[] = {{center.x, min.y}, {max.x, max.y}, {min.x, max.y}};
    polygon(points, 3);
    break;
  }
  }
  ImGui::Dummy(ImVec2(size, size));
}
struct Suspended {
  Suspended() { ed::Suspend(); }
  ~Suspended() { ed::Resume(); }
};
} // namespace
PinIconStyle pinIconStyle(mlir::Type type) {
  if (mlir::isa<ir::ImageType>(type))
    return {PinIconShape::square, IM_COL32(51, 150, 215, 255)};
  if (type.isInteger(64))
    return {PinIconShape::circle, IM_COL32(68, 201, 156, 255)};
  if (auto vector = mlir::dyn_cast<mlir::VectorType>(type);
      vector && vector.getRank() == 1 && vector.getDimSize(0) == 3 &&
      vector.getElementType().isInteger(32))
    return {PinIconShape::diamond, IM_COL32(238, 184, 82, 255)};
  if (mlir::isa<ir::FormatType>(type))
    return {PinIconShape::roundSquare, IM_COL32(147, 112, 219, 255)};
  if (type.isInteger(32))
    return {PinIconShape::triangle, IM_COL32(218, 85, 183, 255)};
  return {PinIconShape::circle, IM_COL32(190, 190, 190, 255)};
}
bool beginGraphEditorHost() {
  auto *viewport = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(viewport->Pos);
  ImGui::SetNextWindowSize(viewport->Size);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0);
  bool visible = ImGui::Begin(
      "MLIR graph editor", nullptr,
      ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
          ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
          ImGuiWindowFlags_NoSavedSettings |
          ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus);
  ImGui::PopStyleVar(2);
  return visible;
}
uintptr_t GraphEditorUI::allocate() {
  if (!nextID)
    throw std::overflow_error("graph editor UI ID space exhausted");
  auto id = nextID;
  nextID = id == (std::numeric_limits<uintptr_t>::max)() ? 0 : id + 1;
  return id;
}
ed::NodeId GraphEditorUI::nodeID(EditorID id) {
  if (auto found = nodes.find(id); found != nodes.end())
    return ed::NodeId(found->second);
  auto handle = allocate();
  nodes.emplace(id, handle);
  reverseNodes.emplace(handle, id);
  return ed::NodeId(handle);
}
uintptr_t GraphEditorUI::pin(EditorID node, bool output, unsigned index) {
  PinKey key{node, output, index};
  if (auto found = pins.find(key); found != pins.end())
    return found->second;
  auto handle = allocate();
  pins.emplace(key, handle);
  reversePins.emplace(handle, key);
  return handle;
}
uintptr_t GraphEditorUI::link(EditorID node, unsigned index) {
  LinkKey key{node, index};
  if (auto found = linkIDs.find(key); found != linkIDs.end())
    return found->second;
  auto handle = allocate();
  linkIDs.emplace(key, handle);
  reverseLinks.emplace(handle, key);
  return handle;
}
bool GraphEditorUI::connected(EditorID id, unsigned result) const {
  for (const auto &node : draft.nodes())
    for (const auto &input : node.inputs)
      if (input && input->node == id && input->result == result)
        return true;
  return false;
}
std::string GraphEditorUI::pinLabel(const DraftNode &node, bool output,
                                    unsigned index) const {
  auto fallback = [&] {
    std::string name = output ? "Out" : "In";
    if ((output ? node.resultTypes.size() : node.operandTypes.size()) > 1)
      name += " " + std::to_string(index);
    return name;
  };
  if (auto symbol = mlir::dyn_cast_or_null<mlir::FlatSymbolRefAttr>(
          node.attributes.get("callee"))) {
    auto contract = draft.contract(symbol.getValue());
    if (mlir::succeeded(contract)) {
      if (output && contract->hostResult)
        return *contract->hostResult == ir::HostResultKind::format ? "Format"
                                                                   : "Value";
      size_t binding = index;
      if (output) {
        if (index >= contract->resultBindings.size() ||
            contract->resultBindings[index] < 0)
          return fallback();
        binding = static_cast<size_t>(contract->resultBindings[index]);
      }
      if (binding < contract->bindings.size()) {
        auto name = bindingName(contract->bindings[binding]);
        unsigned ordinal = 0, count = 0;
        for (size_t i = 0; i < contract->bindings.size(); ++i)
          if (bindingName(contract->bindings[i]) == name) {
            ordinal += i < binding;
            ++count;
          }
        return count > 1 ? name + " " + std::to_string(ordinal) : name;
      }
    }
    return fallback();
  }
  auto at = [&](std::initializer_list<const char *> names) -> std::string {
    return index < names.size() ? *(names.begin() + index) : fallback();
  };
  if (!output) {
    if (node.is<ir::MakeImageOp>())
      return at({"Extent", "Format", "Layers", "Mips", "Image kind"});
    if (node.is<ir::CopyImageOp>() || node.is<ir::BlitImageOp>())
      return at({"Source", "Destination"});
    if (node.is<ir::CloneImageOp>())
      return "Source";
    if (node.is<ir::ResizeImageOp>())
      return at({"Image", "Extent", "Image kind"});
    if (node.is<ir::ConvertFormatOp>())
      return at({"Image", "Format"});
    if (node.is<ir::ConvertResizeImageOp>())
      return at({"Image", "Extent", "Format", "Image kind"});
    if (node.is<ir::InferImageKindOp>())
      return "Extent";
    if (node.is<ir::ImageExtentOp>() || node.is<ir::ImageKindOp>() ||
        node.is<ir::ImageFormatOp>() || node.is<ir::ImageLayersOp>() ||
        node.is<ir::ImageMipsOp>())
      return "Image";
    if (node.is<ir::PresentOp>())
      return "Presented image";
    if (node.terminator)
      return node.inputs.size() == 1 ? "Output"
                                     : "Output " + std::to_string(index);
  } else {
    if (node.is<mlir::arith::ConstantOp>())
      return "Value";
    if (node.is<ir::MakeImageOp>())
      return "Image";
    if (node.is<ir::CopyImageOp>() || node.is<ir::BlitImageOp>())
      return "Updated destination";
    if (node.is<ir::CloneImageOp>())
      return "Clone";
    if (node.is<ir::ResizeImageOp>())
      return "Resized image";
    if (node.is<ir::ConvertFormatOp>() || node.is<ir::ConvertResizeImageOp>())
      return "Converted image";
    if (node.is<ir::ScreenExtentOp>() || node.is<ir::ImageExtentOp>())
      return "Extent";
    if (node.is<ir::InferImageKindOp>() || node.is<ir::ImageKindOp>())
      return "Image kind";
    if (isFormatConstant(node) || node.is<ir::ImageFormatOp>())
      return "Format";
    if (node.is<ir::ImageLayersOp>())
      return "Layers";
    if (node.is<ir::ImageMipsOp>())
      return "Mips";
  }
  return fallback();
}
void GraphEditorUI::drawPinTooltip() {
  auto found = reversePins.find(ed::GetHoveredPin().Get());
  if (found == reversePins.end())
    return;
  const auto &key = found->second;
  auto *node = draft.find(key.node);
  if (!node)
    return;
  const auto &types = key.output ? node->resultTypes : node->operandTypes;
  if (key.index >= types.size())
    return;
  if (ImGui::BeginTooltip()) {
    ImGui::TextUnformatted(pinLabel(*node, key.output, key.index).c_str());
    ImGui::Separator();
    ImGui::Text("Type: %s", typeName(types[key.index]).c_str());
    ImGui::EndTooltip();
  }
}
bool GraphEditorUI::focus(EditorID id) {
  if (!draft.find(id))
    return false;
  ed::ClearSelection();
  ed::SelectNode(nodeID(id));
  ed::NavigateToSelection();
  return true;
}
void GraphEditorUI::widget(DraftNode &node, float width) {
  mlir::Builder builder(draft.context());
  if (node.is<mlir::arith::ConstantOp>()) {
    auto attribute = node.attributes.get("value");
    if (auto integer = mlir::dyn_cast<mlir::IntegerAttr>(attribute)) {
      uint64_t value = integer.getValue().getZExtValue();
      ImGui::TextUnformatted("Value");
      ImGui::SetNextItemWidth(width);
      if (ImGui::InputScalar("##Value", ImGuiDataType_U64, &value)) {
        node.attributes.set("value",
                            builder.getIntegerAttr(integer.getType(), value));
        edited = true;
      }
    } else if (auto extent =
                   mlir::dyn_cast<mlir::DenseIntElementsAttr>(attribute)) {
      std::array<uint32_t, 3> values;
      for (auto [i, component] :
           llvm::enumerate(extent.getValues<llvm::APInt>()))
        values[i] = static_cast<uint32_t>(component.getZExtValue());
      ImGui::TextUnformatted("Extent");
      ImGui::SetNextItemWidth(width);
      if (ImGui::InputScalarN("##Extent", ImGuiDataType_U32, values.data(),
                              3)) {
        node.attributes.set(
            "value", mlir::DenseIntElementsAttr::get(
                         extent.getType(), llvm::ArrayRef<uint32_t>(values)));
        edited = true;
      }
    }
  } else if (isFormatConstant(node) || node.attributes.get("callee")) {
    bool format = isFormatConstant(node);
    std::string preview =
        format
            ? string_VkFormat(static_cast<VkFormat>(formatValue(node)))
            : mlir::cast<mlir::FlatSymbolRefAttr>(node.attributes.get("callee"))
                  .getValue()
                  .str();
    ImGui::TextUnformatted(format ? "Format" : "Workload");
    auto &state = popups[node.id];
    state.requested =
        ImGui::Button((preview + "  v###choice").c_str(), ImVec2(width, 0));
    state.min = ImGui::GetItemRectMin();
    state.max = ImGui::GetItemRectMax();
  } else if (node.is<ir::BarrierOp>()) {
    for (auto name : {"old_layout", "new_layout"}) {
      auto value = static_cast<uint32_t>(
          mlir::cast<mlir::IntegerAttr>(node.attributes.get(name)).getInt());
      ImGui::TextUnformatted(name);
      ImGui::SetNextItemWidth(width);
      ImGui::PushID(name);
      if (ImGui::InputScalar("##layout", ImGuiDataType_U32, &value)) {
        node.attributes.set(name, builder.getI32IntegerAttr(value));
        edited = true;
      }
      ImGui::PopID();
    }
  }
}
void GraphEditorUI::popup(DraftNode &node) {
  auto found = popups.find(node.id);
  if (found == popups.end())
    return;
  auto &state = found->second;
  // These are canvas coordinates until Suspend; convert BOTH corners once.
  auto min = ed::CanvasToScreen(state.min);
  auto max = ed::CanvasToScreen(state.max);
  Suspended suspended;
  ImGui::PushID(std::to_string(node.id).c_str());
  auto *viewport = ImGui::GetMainViewport();
  // A minimized native surface may still get a final UI frame.
  if (viewport->Size.x <= 0 || viewport->Size.y <= 0) {
    if (ImGui::BeginPopup("Node choice")) {
      ImGui::CloseCurrentPopup();
      ImGui::EndPopup();
    }
    state.requested = false;
    ImGui::PopID();
    return;
  }
  if (state.requested)
    ImGui::OpenPopup("Node choice");
  if (ImGui::IsPopupOpen("Node choice")) {
    auto style = ImGui::GetStyle();
    float margin = style.DisplaySafeAreaPadding.x;
    float left = viewport->Pos.x + margin;
    float top = viewport->Pos.y + style.DisplaySafeAreaPadding.y;
    float right = viewport->Pos.x + viewport->Size.x - margin;
    float bottom =
        viewport->Pos.y + viewport->Size.y - style.DisplaySafeAreaPadding.y;
    float width = (std::min)((std::max)(1.0F, max.x - min.x),
                             (std::max)(1.0F, right - left));
    float height = (std::min)(ImGui::GetFrameHeightWithSpacing() * 9,
                              (std::max)(1.0F, bottom - top));
    float x = std::clamp(min.x, left, (std::max)(left, right - width));
    float y = max.y + style.ItemSpacing.y;
    if (y + height > bottom)
      y = min.y - style.ItemSpacing.y - height;
    y = std::clamp(y, top, (std::max)(top, bottom - height));
    ImGui::SetNextWindowPos(ImVec2(x, y));
    ImGui::SetNextWindowSize(ImVec2(width, height));
    if (ImGui::BeginPopup("Node choice")) {
      if (isFormatConstant(node)) {
        auto current = formatValue(node);
        ImGui::SetNextItemWidth(-1);
        ImGui::InputText("##Filter", state.filter.data(), state.filter.size());
        if (ImGui::IsItemHovered())
          ImGui::SetTooltip("Filter supported formats");
        // Keep the filter reachable when default focus scrolls to the current
        // format far down the supported list.
        if (ImGui::BeginChild("Formats", ImVec2(0, 0))) {
          for (auto format : vk::getAllFormats()) {
            auto value = static_cast<uint32_t>(format);
            auto name = string_VkFormat(static_cast<VkFormat>(value));
            if (!ir::isSupportedFormat(value) ||
                (*state.filter.data() &&
                 !std::strstr(name, state.filter.data())))
              continue;
            bool selected = value == current;
            if (ImGui::Selectable(name, selected)) {
              if (!selected) {
                if (ir::formatDescription(value).empty()) {
                  node.operation =
                      ir::FormatExplicitOp::getOperationName().str();
                  node.attributes.set(
                      "value", mlir::StringAttr::get(draft.context(),
                                                     ir::formatName(value)));
                } else {
                  node.operation = ir::FormatOp::getOperationName().str();
                  node.attributes.set(
                      "value", ir::FormatAttr::get(draft.context(), value));
                }
                edited = true;
              }
              ImGui::CloseCurrentPopup();
            }
            if (selected)
              ImGui::SetItemDefaultFocus();
          }
        }
        ImGui::EndChild();
      } else if (auto symbol = mlir::dyn_cast_or_null<mlir::FlatSymbolRefAttr>(
                     node.attributes.get("callee"))) {
        auto current = draft.contract(symbol.getValue());
        for (const auto &[name, contract] : choices) {
          if (mlir::failed(current) || contract != *current)
            continue;
          bool selected = symbol.getValue() == name;
          if (ImGui::Selectable(name.c_str(), selected)) {
            if (!selected) {
              ir::GraphBuilder prototype(*draft.context());
              auto external = prototype.declareWorkload(name, contract);
              if (mlir::succeeded(external) &&
                  mlir::succeeded(draft.addDeclaration(*external))) {
                node.attributes.set("callee", mlir::FlatSymbolRefAttr::get(
                                                  draft.context(), name));
                edited = true;
              }
            }
            ImGui::CloseCurrentPopup();
          }
          if (selected)
            ImGui::SetItemDefaultFocus();
        }
      }
      if (ImGui::IsKeyPressed(ImGuiKey_Escape))
        ImGui::CloseCurrentPopup();
      ImGui::EndPopup();
    }
  }
  state.requested = false;
  ImGui::PopID();
}
void GraphEditorUI::drawNode(const DraftNode &node) {
  const auto &title = node.operation;
  std::vector<std::string> inputs, outputs;
  float width = ImGui::CalcTextSize(title.c_str()).x;
  bool hasWidget = node.is<mlir::arith::ConstantOp>() ||
                   isFormatConstant(node) || node.is<ir::BarrierOp>() ||
                   node.attributes.get("callee");
  if (hasWidget)
    width = (std::max)(width, ImGui::GetFontSize() * 20);
  if (isFormatConstant(node)) {
    auto value = formatValue(node);
    width = (std::max)(
        width,
        ImGui::CalcTextSize(string_VkFormat(static_cast<VkFormat>(value))).x +
            ImGui::GetFrameHeight() + ImGui::GetStyle().FramePadding.x * 2);
  } else if (auto symbol = mlir::dyn_cast_or_null<mlir::FlatSymbolRefAttr>(
                 node.attributes.get("callee")))
    width = (std::max)(width,
                       ImGui::CalcTextSize(symbol.getValue().str().c_str()).x +
                           ImGui::GetFrameHeight() +
                           ImGui::GetStyle().FramePadding.x * 2);
  for (unsigned i = 0; i < node.inputs.size(); ++i)
    inputs.push_back(pinLabel(node, false, i));
  for (unsigned i = 0; i < node.resultTypes.size(); ++i)
    outputs.push_back(pinLabel(node, true, i));
  auto rows = (std::max)(inputs.size(), outputs.size());
  for (size_t i = 0; i < rows; ++i) {
    float in = i < inputs.size() ? pinWidth(inputs[i]) : 0;
    float out = i < outputs.size() ? pinWidth(outputs[i]) : 0;
    width = (std::max)(width,
                       in + out + (in && out ? ImGui::GetFontSize() * 2 : 0));
  }
  ed::PushStyleVar(ed::StyleVar_NodePadding, ImVec4(8, 4, 8, 8));
  if (node.id == diagnosticNode) {
    ed::PushStyleColor(ed::StyleColor_NodeBorder, ImColor(255, 80, 80));
    ed::PushStyleVar(ed::StyleVar_NodeBorderWidth, 3.0F);
  }
  ed::BeginNode(nodeID(node.id));
  ImGui::PushID(std::to_string(node.id).c_str());
  float origin = ImGui::GetCursorPosX();
  auto titleStart = ImGui::GetCursorScreenPos();
  ImGui::TextUnformatted(title.c_str());
  ImGui::SameLine(0, 0);
  ImGui::Dummy(
      ImVec2((std::max)(0.0F, width - ImGui::CalcTextSize(title.c_str()).x),
             ImGui::GetTextLineHeight()));
  auto titleEnd = ImGui::GetItemRectMax();
  ImGui::Dummy(ImVec2(0, 4));
  widget(*draft.find(node.id), width);
  for (unsigned i = 0; i < rows; ++i) {
    float y = ImGui::GetCursorPosY();
    if (i < inputs.size()) {
      ImGui::SetCursorPosX(origin);
      ed::BeginPin(ed::PinId(pin(node.id, false, i)), ed::PinKind::Input);
      ed::PinPivotAlignment(ImVec2(0, .5F));
      ed::PinPivotSize(ImVec2(0, 0));
      drawPinIcon(node.operandTypes[i], node.inputs[i].has_value(),
                  pinError(node.id, false, i));
      ImGui::SameLine(0, ImGui::GetStyle().ItemInnerSpacing.x);
      ImGui::TextUnformatted(inputs[i].c_str());
      ed::EndPin();
    }
    if (i < outputs.size()) {
      ImGui::SetCursorPos(ImVec2(origin + width - pinWidth(outputs[i]), y));
      ed::BeginPin(ed::PinId(pin(node.id, true, i)), ed::PinKind::Output);
      ed::PinPivotAlignment(ImVec2(1, .5F));
      ed::PinPivotSize(ImVec2(0, 0));
      ImGui::TextUnformatted(outputs[i].c_str());
      ImGui::SameLine(0, ImGui::GetStyle().ItemInnerSpacing.x);
      drawPinIcon(node.resultTypes[i], connected(node.id, i),
                  pinError(node.id, true, i));
      ed::EndPin();
    }
  }
  ImGui::PopID();
  ed::EndNode();
  if (node.id == diagnosticNode) {
    ed::PopStyleVar();
    ed::PopStyleColor();
  }
  if (ImGui::IsItemVisible()) {
    ImVec2 min{titleStart.x - 8, titleStart.y - 4};
    ImVec2 max{titleEnd.x + 8, titleEnd.y + 4};
    auto *draw = ed::GetNodeBackgroundDrawList(nodeID(node.id));
    draw->AddRectFilled(min, max,
                        node.id == diagnosticNode ? IM_COL32(135, 40, 40, 255)
                                                  : IM_COL32(48, 74, 102, 255),
                        ed::GetStyle().NodeRounding,
                        ImDrawFlags_RoundCornersTop);
    draw->AddLine(ImVec2(min.x, max.y), max, IM_COL32(255, 255, 255, 32));
  }
  ed::PopStyleVar();
  popup(*draft.find(node.id));
}
void GraphEditorUI::layout() {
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
      ed::SetNodePosition(nodeID(node.id),
                          ImVec2(static_cast<float>(rank * 420), lanes[rank]));
    lanes[rank] += (std::max)(140.0F, ed::GetNodeSize(nodeID(node.id)).y) + 35;
  }
  if (navigate) {
    ed::NavigateToContent(0);
    navigate = false;
  }
}
void GraphEditorUI::place(EditorID id) {
  ed::SetNodePosition(nodeID(id), ed::ScreenToCanvas(createPosition));
  positioned.insert(id);
  edited = true;
}
bool GraphEditorUI::draw() {
  edited = false;
  {
    Suspended suspended;
    std::erase_if(popups, [&](const auto &entry) {
      if (draft.find(entry.first))
        return false;
      ImGui::PushID(std::to_string(entry.first).c_str());
      if (ImGui::BeginPopup("Node choice")) {
        ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
      }
      ImGui::PopID();
      return true;
    });
  }
  for (const auto &node : draft.nodes())
    drawNode(node);
  links();
  layout();
  {
    Suspended suspended;
    if (ed::ShowBackgroundContextMenu()) {
      createPosition = ImGui::GetMousePos();
      ImGui::OpenPopup("Create operation");
    }
    if (ImGui::BeginPopup("Create operation")) {
      createMenu();
      if (ImGui::IsKeyPressed(ImGuiKey_Escape))
        ImGui::CloseCurrentPopup();
      ImGui::EndPopup();
    }
  }
  return edited;
}
void GraphEditorUI::links() {
  for (const auto &node : draft.nodes())
    for (auto [index, input] : llvm::enumerate(node.inputs))
      if (input)
        ed::Link(ed::LinkId(link(node.id, static_cast<unsigned>(index))),
                 ed::PinId(pin(input->node, true, input->result)),
                 ed::PinId(pin(node.id, false, index)),
                 pinError(node.id, false, static_cast<unsigned>(index))
                     ? ImColor(255, 80, 80)
                     : ImColor(255, 255, 255),
                 pinError(node.id, false, static_cast<unsigned>(index)) ? 3.0F
                                                                        : 1.0F);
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
        if (draft.connect(consumer.node, consumer.index,
                          {producer.node, producer.index}))
          edited = true;
      }
    }
  }
  ed::EndCreate();
  if (ed::BeginDelete()) {
    ed::LinkId link;
    while (ed::QueryDeletedLink(&link))
      if (auto found = reverseLinks.find(link.Get());
          found != reverseLinks.end() && draft.find(found->second.node) &&
          found->second.index < draft.find(found->second.node)->inputs.size() &&
          ed::AcceptDeletedItem()) {
        draft.disconnect(found->second.node, found->second.index);
        edited = true;
      }
    ed::NodeId id;
    while (ed::QueryDeletedNode(&id)) {
      auto found = reverseNodes.find(id.Get());
      auto *node =
          found != reverseNodes.end() ? draft.find(found->second) : nullptr;
      if (node && !node->terminator && ed::AcceptDeletedItem()) {
        auto semantic = node->id;
        if (draft.erase(semantic)) {
          positioned.erase(semantic);
          edited = true;
        }
      } else
        ed::RejectDeletedItem();
    }
  }
  ed::EndDelete();
}
bool GraphEditorUI::pinError(EditorID id, bool output, unsigned index) const {
  if (!diagnosticNode)
    return false;
  if (id == diagnosticNode &&
      (!diagnosticOperand || (!output && index == *diagnosticOperand)))
    return true;
  if (output) {
    auto *node = draft.find(diagnosticNode);
    if (node)
      for (unsigned i = 0; i < node->inputs.size(); ++i)
        if ((!diagnosticOperand || i == *diagnosticOperand) &&
            node->inputs[i] && node->inputs[i]->node == id &&
            node->inputs[i]->result == index)
          return true;
  } else if (!diagnosticOperand) {
    auto *node = draft.find(id);
    return node && index < node->inputs.size() && node->inputs[index] &&
           node->inputs[index]->node == diagnosticNode;
  }
  return false;
}
void GraphEditorUI::createMenu() {
  ir::GraphBuilder prototype(*draft.context());
  auto extent = prototype.extent({16, 16, 1});
  auto format = prototype.format(VK_FORMAT_R8G8B8A8_UNORM);
  auto image = prototype.makeImage(extent, format);
  auto append = [&](mlir::Value value) {
    place(draft.append(*value.getDefiningOp()));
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
    place(draft.append(*operation.getOperation()));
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
          place(draft.append(*operation));
        }
      }
    ImGui::EndMenu();
  }
}
} // namespace imvk::examples
