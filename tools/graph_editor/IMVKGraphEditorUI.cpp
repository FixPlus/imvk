#include "IMVKGraphEditorUI.hpp"
#include "GraphLayout.hpp"
#include "imvk/graph/IR/Builders.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <stdexcept>
#include <type_traits>
#include <vulkan/vk_enum_string_helper.h>
#include <vulkan/vulkan_format_traits.hpp>

namespace ed = ax::NodeEditor;
namespace imvk::utils {
using ir::editor::DraftNode;
using ir::editor::EditorID;
namespace {
constexpr VkImageLayout barrierLayouts[] = {
    VK_IMAGE_LAYOUT_UNDEFINED,
    VK_IMAGE_LAYOUT_GENERAL,
    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
    VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
    VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_PRESENT_SRC_KHR};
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
float iconSize() { return ImGui::GetTextLineHeight(); }
} // namespace
float graphPinWidth(const std::string &label) {
  return ImGui::CalcTextSize(label.c_str()).x +
         ImGui::GetStyle().ItemInnerSpacing.x + iconSize();
}
void drawGraphPinTooltip(const graph::debug::Pin &pin) {
  std::string body = "Type: " + pin.type;
  if (pin.layout) {
    body += "\nLayout: ";
    body += string_VkImageLayout(static_cast<VkImageLayout>(*pin.layout));
    if (pin.scope) {
      body += "\nStages: ";
      body += pin.scope->stages ? string_VkPipelineStageFlags(pin.scope->stages)
                                : "None";
      body += "\nAccess: ";
      body +=
          pin.scope->access ? string_VkAccessFlags(pin.scope->access) : "None";
    } else
      body += "\nAccess scope: resolved during compilation";
  }
  const auto &style = ImGui::GetStyle();
  float maxWidth =
      (std::max)(1.0F, (std::min)(ImGui::GetFontSize() * 40,
                                  ImGui::GetMainViewport()->WorkSize.x -
                                      2 * (style.WindowPadding.x +
                                           style.DisplaySafeAreaPadding.x)));
  float width =
      (std::min)(maxWidth, (std::max)(ImGui::CalcTextSize(pin.label.c_str()).x,
                                      ImGui::CalcTextSize(body.c_str()).x));
  float height =
      ImGui::CalcTextSize(pin.label.c_str(), nullptr, false, width).y +
      ImGui::CalcTextSize(body.c_str(), nullptr, false, width).y +
      2 * style.ItemSpacing.y + (std::max)(style.SeparatorSize, 1.0F);
  // ImGui recycles one tooltip window across pins. Supply the new content size
  // before BeginTooltip positions and draws its frame, instead of auto-fitting
  // from the previous pin's text. Wrap at the same measured width when drawing.
  ImGui::SetNextWindowContentSize(ImVec2(width, height));
  if (ImGui::BeginTooltip()) {
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + width);
    ImGui::TextUnformatted(pin.label.c_str());
    ImGui::Separator();
    ImGui::TextUnformatted(body.c_str());
    ImGui::PopTextWrapPos();
    ImGui::EndTooltip();
  }
}
void drawPinIcon(PinIconStyle style, bool connected, bool error) {
  const float size = iconSize();
  auto start = ImGui::GetCursorScreenPos();
  ImVec2 center{start.x + size * .5F, start.y + size * .5F};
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
namespace {
struct Suspended {
  Suspended() { ed::Suspend(); }
  ~Suspended() { ed::Resume(); }
};
} // namespace
PinIconStyle pinIconStyle(mlir::Type type) {
  return pinIconStyle(graph::debug::valueKind(type));
}
PinIconStyle pinIconStyle(graph::debug::ValueKind kind) {
  using K = graph::debug::ValueKind;
  switch (kind) {
  case K::image:
    return {PinIconShape::square, IM_COL32(51, 150, 215, 255)};
  case K::readback:
    return {PinIconShape::roundSquare, IM_COL32(68, 201, 156, 255)};
  case K::integer:
    return {PinIconShape::circle, IM_COL32(68, 201, 156, 255)};
  case K::extent:
    return {PinIconShape::diamond, IM_COL32(238, 184, 82, 255)};
  case K::format:
    return {PinIconShape::roundSquare, IM_COL32(147, 112, 219, 255)};
  case K::imageKind:
    return {PinIconShape::triangle, IM_COL32(218, 85, 183, 255)};
  case K::other:
    return {PinIconShape::circle, IM_COL32(190, 190, 190, 255)};
  }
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
      ImGuiWindowFlags_MenuBar | ImGuiWindowFlags_NoResize |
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
mlir::Type GraphEditorUI::previewInputType(const DraftNode &node) const {
  auto type = node.variadicInputType();
  auto *source = draggedOutput ? draft.find(draggedOutput->node) : nullptr;
  return type && source && source->id != node.id &&
                 draggedOutput->result < source->resultTypes.size() &&
                 source->resultTypes[draggedOutput->result] == type
             ? type
             : mlir::Type{};
}
std::string GraphEditorUI::pinLabel(const DraftNode &node, bool output,
                                    unsigned index) const {
  if (!output && node.terminator && index < node.inputs.size())
    return draft.outputName(index).str();
  std::optional<ir::WorkloadContract> contract;
  if (auto symbol = mlir::dyn_cast_or_null<mlir::FlatSymbolRefAttr>(
          node.attributes.get("callee"))) {
    auto decoded = draft.contract(symbol.getValue());
    if (mlir::succeeded(decoded))
      contract = std::move(*decoded);
  }
  return graph::debug::pinLabel(node.operation, output, index,
                                output ? node.resultTypes.size()
                                       : node.operandTypes.size(),
                                contract ? &*contract : nullptr);
}
void GraphEditorUI::drawTooltips() {
  if (titleHovered) {
    if (const auto *node = draft.find(*titleHovered)) {
      // Like pin tooltips, draw after ed::End in screen coordinates. Set the
      // new size before BeginTooltip reuses the previous tooltip's window.
      const auto &style = ImGui::GetStyle();
      float width = (std::max)(
          1.0F, (std::min)(ImGui::CalcTextSize(node->operation.c_str()).x,
                           ImGui::GetMainViewport()->WorkSize.x -
                               2 * (style.WindowPadding.x +
                                    style.DisplaySafeAreaPadding.x)));
      float height =
          ImGui::CalcTextSize(node->operation.c_str(), nullptr, false, width).y;
      ImGui::SetNextWindowContentSize(ImVec2(width, height));
      if (ImGui::BeginTooltip()) {
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + width);
        ImGui::TextUnformatted(node->operation.c_str());
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
      }
      return;
    }
  }
  if (outputNameHovered) {
    ImGui::SetTooltip("Export name. Press Enter or leave the field to save.");
    return;
  }
  auto found = reversePins.find(ed::GetHoveredPin().Get());
  if (found == reversePins.end())
    return;
  const auto &key = found->second;
  auto *node = draft.find(key.node);
  if (!node)
    return;
  const auto &types = key.output ? node->resultTypes : node->operandTypes;
  auto type =
      key.index < types.size()
          ? types[key.index]
          : (!key.output && key.index == types.size() ? previewInputType(*node)
                                                      : mlir::Type{});
  if (!type)
    return;
  graph::debug::Pin description;
  description.label = pinLabel(*node, key.output, key.index);
  description.type = typeName(type);
  if (node->is<ir::BarrierOp>() && key.index < node->inputs.size()) {
    auto layouts = mlir::cast<mlir::DenseI32ArrayAttr>(
        node->attributes.get(key.output ? "new_layouts" : "old_layouts"));
    auto scopes = mlir::dyn_cast_or_null<mlir::ArrayAttr>(node->attributes.get(
        key.output ? "destination_scopes" : "source_scopes"));
    if (scopes) {
      auto attr = mlir::cast<ir::ImageAccessAttr>(scopes[key.index]);
      description.scope = ir::ImageAccess{attr.getStages(), attr.getAccess(),
                                          attr.getUsage(), attr.getLayout()};
    }
    description.layout = layouts[key.index];
  }
  drawGraphPinTooltip(description);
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
  if (node.terminator) {
    if (ImGui::RadioButton("No presentation", !draft.presentedOutput()) &&
        draft.presentedOutput()) {
      draft.setPresentedOutput(std::nullopt);
      edited = true;
    }
  } else if (node.is<mlir::arith::ConstantOp>()) {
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
    auto &state = popups[node.id];
    state.requested = false;
    for (unsigned i = 0; i < node.inputs.size(); ++i) {
      ImGui::PushID(static_cast<int>(i));
      for (auto name : {"old_layouts", "new_layouts"}) {
        auto layouts =
            mlir::cast<mlir::DenseI32ArrayAttr>(node.attributes.get(name));
        auto value = static_cast<VkImageLayout>(layouts[i]);
        ImGui::Text("Image %u %s", i,
                    name[0] == 'o' ? "source" : "destination");
        ImGui::PushID(name);
        bool source = name[0] == 'o';
        if (ImGui::Button(
                (std::string(string_VkImageLayout(value)) + "  v###layout")
                    .c_str(),
                ImVec2(width, 0))) {
          state.requested = true;
          state.image = i;
          state.sourceLayout = source;
        }
        if (state.image == i && state.sourceLayout == source) {
          state.min = ImGui::GetItemRectMin();
          state.max = ImGui::GetItemRectMax();
        }
        ImGui::PopID();
      }
      ImGui::PopID();
    }
  }
}
void GraphEditorUI::returnInput(const DraftNode &node, unsigned index,
                                float width) {
  auto handle = pin(node.id, false, index);
  auto name = draft.outputName(index);
  auto &state = outputEdits[handle];
  if (state.buffer.empty() || state.source != name) {
    state.source = name.str();
    state.buffer.assign(name.begin(), name.end());
    state.buffer.resize((std::max)(size_t{128}, name.size() + 1), '\0');
    state.invalid = false;
  }
  auto start = ImGui::GetCursorPos();
  ImGui::SetCursorPosY(start.y + ImGui::GetStyle().FramePadding.y);
  ed::BeginPin(ed::PinId(handle), ed::PinKind::Input);
  ed::PinPivotAlignment(ImVec2(0, .5F));
  ed::PinPivotSize(ImVec2(0, 0));
  drawPinIcon(pinIconStyle(node.operandTypes[index]),
              node.inputs[index].has_value(), pinError(node.id, false, index));
  ed::EndPin();
  auto spacing = ImGui::GetStyle().ItemInnerSpacing.x;
  auto radioWidth =
      ImGui::GetFrameHeight() + spacing + ImGui::CalcTextSize("Present").x;
  ImGui::SetCursorPos(ImVec2(start.x + iconSize() + spacing, start.y));
  ImGui::PushID(reinterpret_cast<void *>(handle));
  ImGui::SetNextItemWidth(width - iconSize() - spacing * 2 - radioWidth);
  if (state.invalid)
    ImGui::PushStyleColor(ImGuiCol_FrameBg, IM_COL32(105, 35, 35, 255));
  auto resize = [](ImGuiInputTextCallbackData *data) {
    auto &buffer = *static_cast<std::vector<char> *>(data->UserData);
    buffer.resize(data->BufSize);
    data->Buf = buffer.data();
    return 0;
  };
  bool accepted = ImGui::InputTextWithHint(
      "##OutputName", "Output name", state.buffer.data(), state.buffer.size(),
      ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_CallbackResize,
      resize, &state.buffer);
  if (state.invalid)
    ImGui::PopStyleColor();
  if (accepted || ImGui::IsItemDeactivatedAfterEdit()) {
    llvm::StringRef candidate(state.buffer.data());
    state.invalid = !draft.renameOutput(index, candidate);
    if (!state.invalid && candidate != name) {
      state.source = candidate.str();
      edited = true;
    }
  }
  // Only test hover in canvas space. Render the tooltip after ed::End(), when
  // ImGui's mouse position, clipping and viewport are back in screen space.
  outputNameHovered |= ImGui::IsItemHovered();
  ImGui::SameLine(0, spacing);
  if (ImGui::RadioButton("Present", draft.presentedOutput() == index) &&
      draft.presentedOutput() != index) {
    draft.setPresentedOutput(index);
    edited = true;
  }
  if (state.invalid)
    ImGui::TextColored(ImVec4(1, .35F, .35F, 1),
                       "Use a unique, nonempty name.");
  ImGui::PopID();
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
      } else if (node.is<ir::BarrierOp>()) {
        auto name = state.sourceLayout ? "old_layouts" : "new_layouts";
        auto layouts =
            mlir::cast<mlir::DenseI32ArrayAttr>(node.attributes.get(name));
        if (state.image >= layouts.size())
          ImGui::CloseCurrentPopup();
        else
          for (auto layout : barrierLayouts) {
            if (!state.sourceLayout && layout == VK_IMAGE_LAYOUT_UNDEFINED)
              continue;
            bool selected = layouts[state.image] == layout;
            if (ImGui::Selectable(string_VkImageLayout(layout), selected)) {
              if (!selected) {
                llvm::SmallVector<int32_t> values(layouts.asArrayRef());
                values[state.image] = layout;
                mlir::Builder builder(draft.context());
                node.attributes.set(name, builder.getDenseI32ArrayAttr(values));
                node.attributes.erase("source_scopes");
                node.attributes.erase("destination_scopes");
                edited = true;
              }
              ImGui::CloseCurrentPopup();
            }
            if (selected)
              ImGui::SetItemDefaultFocus();
          }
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
  auto label = mlir::dyn_cast_or_null<mlir::StringAttr>(node.attributes.get("imvk.editor_label"));
  const auto title = label ? label.getValue().str() : node.operation;
  std::vector<std::string> inputs, outputs;
  float width = ImGui::CalcTextSize(title.c_str()).x;
  bool hasWidget = node.is<mlir::arith::ConstantOp>() ||
                   isFormatConstant(node) || node.is<ir::BarrierOp>() ||
                   node.attributes.get("callee") || node.variadicInputType();
  if (hasWidget)
    width = (std::max)(width, ImGui::GetFontSize() * 20);
  if (node.is<ir::BarrierOp>())
    for (auto name : {"old_layouts", "new_layouts"})
      for (auto layout :
           mlir::cast<mlir::DenseI32ArrayAttr>(node.attributes.get(name))
               .asArrayRef())
        width = (std::max)(
            width, ImGui::CalcTextSize(
                       string_VkImageLayout(static_cast<VkImageLayout>(layout)))
                           .x +
                       ImGui::GetFrameHeight() +
                       ImGui::GetStyle().FramePadding.x * 2);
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
  auto previewType = previewInputType(node);
  if (previewType)
    inputs.push_back("+ " + pinLabel(node, false, node.inputs.size()));
  for (unsigned i = 0; i < node.resultTypes.size(); ++i)
    outputs.push_back(pinLabel(node, true, i));
  auto rows = (std::max)(inputs.size(), outputs.size());
  for (size_t i = 0; i < rows; ++i) {
    float in = i < inputs.size() ? graphPinWidth(inputs[i]) : 0;
    if (node.terminator && i < node.inputs.size())
      in = ImGui::GetFontSize() * 20;
    float out = i < outputs.size() ? graphPinWidth(outputs[i]) : 0;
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
  if (label && ImGui::IsItemHovered())
    titleHovered = node.id;
  ImGui::SameLine(0, 0);
  ImGui::Dummy(
      ImVec2((std::max)(0.0F, width - ImGui::CalcTextSize(title.c_str()).x),
             ImGui::GetTextLineHeight()));
  auto titleEnd = ImGui::GetItemRectMax();
  ImGui::Dummy(ImVec2(0, 4));
  widget(*draft.find(node.id), width);
  for (unsigned i = 0; i < rows; ++i) {
    float y = ImGui::GetCursorPosY();
    if (i < node.inputs.size() && node.terminator) {
      ImGui::SetCursorPosX(origin);
      returnInput(node, i, width);
    } else if (i < inputs.size()) {
      ImGui::SetCursorPosX(origin);
      ed::BeginPin(ed::PinId(pin(node.id, false, i)), ed::PinKind::Input);
      ed::PinPivotAlignment(ImVec2(0, .5F));
      ed::PinPivotSize(ImVec2(0, 0));
      bool preview = i == node.inputs.size();
      drawPinIcon(pinIconStyle(preview ? previewType : node.operandTypes[i]),
                  !preview && node.inputs[i].has_value(),
                  !preview && pinError(node.id, false, i));
      ImGui::SameLine(0, ImGui::GetStyle().ItemInnerSpacing.x);
      ImGui::TextUnformatted(inputs[i].c_str());
      ed::EndPin();
    }
    if (i < outputs.size()) {
      ImGui::SetCursorPos(
          ImVec2(origin + width - graphPinWidth(outputs[i]), y));
      ed::BeginPin(ed::PinId(pin(node.id, true, i)), ed::PinKind::Output);
      ed::PinPivotAlignment(ImVec2(1, .5F));
      ed::PinPivotSize(ImVec2(0, 0));
      ImGui::TextUnformatted(outputs[i].c_str());
      ImGui::SameLine(0, ImGui::GetStyle().ItemInnerSpacing.x);
      drawPinIcon(pinIconStyle(node.resultTypes[i]), connected(node.id, i),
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
  bool missing = std::any_of(draft.nodes().begin(), draft.nodes().end(),
                             [&](const auto &node) { return !positioned.contains(node.id); });
  if (missing) {
    std::vector<LayoutNode> nodes;
    std::vector<LayoutEdge> edges;
    std::map<EditorID, size_t> indices;
    for (const auto &node : draft.nodes()) {
      auto size = ed::GetNodeSize(nodeID(node.id));
      // The first canvas frame measures nodes before initial placement.
      if (size.x <= 0 || size.y <= 0)
        return;
      indices.emplace(node.id, nodes.size());
      nodes.push_back(
          {node.id, size.x, size.y, isLayoutAuxiliary(node.operation)});
    }
    for (const auto &node : draft.nodes())
      for (const auto &input : node.inputs)
        if (input && indices.contains(input->node))
          edges.push_back({indices.at(input->node), indices.at(node.id)});
    auto screen = ed::GetScreenSize();
    auto positions =
        algorithm == GraphLayoutAlgorithm::compact
            ? compactGraphLayout(nodes, edges,
                                 screen.x / (std::max)(screen.y, 1.F))
            : originalGraphLayout(nodes, edges, GraphLayoutView::source);
    struct Bounds {
      ImVec2 min, max;
    };
    const bool incremental = !positioned.empty();
    std::vector<Bounds> occupied;
    for (const auto &node : draft.nodes())
      if (positioned.contains(node.id)) {
        auto i = indices.at(node.id);
        auto pos = ed::GetNodePosition(nodeID(node.id));
        occupied.push_back(
            {pos, {pos.x + nodes[i].width, pos.y + nodes[i].height}});
      }
    for (const auto &node : draft.nodes())
      if (positioned.insert(node.id).second) {
        auto i = indices.at(node.id);
        auto point = positions[i];
        // Unplaced imported/appended nodes must not disturb existing manual
        // positions. Move only the newcomer below any occupied rectangles.
        bool collision;
        if (incremental)
          do {
            collision = false;
            for (auto bound : occupied)
              if (point.x < bound.max.x + 35 &&
                  point.x + nodes[i].width + 35 > bound.min.x &&
                  point.y < bound.max.y + 35 &&
                  point.y + nodes[i].height + 35 > bound.min.y) {
                point.y = bound.max.y + 35;
                collision = true;
              }
          } while (collision);
        ed::SetNodePosition(nodeID(node.id), {point.x, point.y});
        occupied.push_back(
            {{point.x, point.y},
             {point.x + nodes[i].width, point.y + nodes[i].height}});
      }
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
  titleHovered.reset();
  outputNameHovered = false;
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
  const auto dragButton = ed::GetConfig().DragButtonIndex;
  if (ImGui::IsMouseClicked(dragButton)) {
    pressedOutput.reset();
    if (auto found = reversePins.find(ed::GetHoveredPin().Get());
        found != reversePins.end() && found->second.output)
      pressedOutput = {found->second.node, found->second.index};
  }
  if (ed::BeginCreate()) {
    // Neither query reports an endpoint over a node body. Keep the source for
    // the whole gesture, including a direct move from the pressed pin to a
    // body.
    if (!draggedOutput)
      draggedOutput = pressedOutput;
    ed::PinId a, b;
    bool newLink = ed::QueryNewLink(&a, &b);
    // Over empty canvas node-editor exposes the dragged endpoint as a new-node
    // query instead of a new-link query.
    if (newLink || ed::QueryNewNode(&a)) {
      draggedOutput.reset();
      if (auto found = reversePins.find(a.Get());
          found != reversePins.end() && found->second.output)
        draggedOutput = {found->second.node, found->second.index};
    }
    if (newLink && a && b) {
      auto first = reversePins.find(a.Get()),
           second = reversePins.find(b.Get());
      bool valid = first != reversePins.end() && second != reversePins.end();
      PinKey producer{}, consumer{};
      if (valid) {
        producer = first->second.output ? first->second : second->second;
        consumer = first->second.output ? second->second : first->second;
        auto *source = draft.find(producer.node),
             *target = draft.find(consumer.node);
        auto type = target && consumer.index < target->operandTypes.size()
                        ? target->operandTypes[consumer.index]
                        : (target && consumer.index == target->inputs.size()
                               ? target->variadicInputType()
                               : mlir::Type{});
        valid = source && target && producer.output && !consumer.output &&
                producer.node != consumer.node &&
                producer.index < source->resultTypes.size() && type &&
                source->resultTypes[producer.index] == type;
      }
      if (!valid)
        ed::RejectNewItem(ImVec4(1, 0.2F, 0.2F, 1), 2);
      else if (ed::AcceptNewItem()) {
        if (draft.connect(consumer.node, consumer.index,
                          {producer.node, producer.index}))
          edited = true;
        draggedOutput.reset();
      }
    }
  } else
    draggedOutput.reset();
  ed::EndCreate();
  if (!ImGui::IsMouseDown(dragButton))
    pressedOutput.reset();
  if (ed::BeginDelete()) {
    std::vector<LinkKey> deleted;
    ed::LinkId link;
    while (ed::QueryDeletedLink(&link))
      if (auto found = reverseLinks.find(link.Get());
          found != reverseLinks.end() && draft.find(found->second.node) &&
          found->second.index < draft.find(found->second.node)->inputs.size() &&
          ed::AcceptDeletedItem()) {
        deleted.push_back(found->second);
        edited = true;
      }
    // Node-editor reports the old indices for the whole deletion batch.
    std::sort(deleted.begin(), deleted.end(), std::greater<>());
    for (auto key : deleted)
      disconnect(key.node, key.index);
    ed::NodeId id;
    while (ed::QueryDeletedNode(&id)) {
      auto found = reverseNodes.find(id.Get());
      auto *node =
          found != reverseNodes.end() ? draft.find(found->second) : nullptr;
      if (node && !node->terminator && ed::AcceptDeletedItem()) {
        auto semantic = node->id;
        for (const auto &other : draft.nodes())
          for (size_t i = other.inputs.size(); i > 0; --i)
            if (other.inputs[i - 1] && other.inputs[i - 1]->node == semantic)
              disconnect(other.id, static_cast<unsigned>(i - 1));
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
void GraphEditorUI::disconnect(EditorID node, unsigned index) {
  bool variadic = draft.find(node)->variadicInputType() != nullptr;
  if (variadic)
    if (auto found = pins.find({node, false, index}); found != pins.end())
      outputEdits.erase(found->second);
  draft.disconnect(node, index);
  if (!variadic)
    return;
  // Keep surviving ports and links attached to their original UI handles when
  // their operand indices shift, including selected links in a deletion batch.
  auto shift = [=](auto &forward, auto &reverse, auto affected) {
    using Map = std::decay_t<decltype(forward)>;
    std::vector<typename Map::value_type> moved;
    for (auto it = forward.begin(); it != forward.end();) {
      auto key = it->first;
      if (key.node != node || key.index < index || !affected(key)) {
        ++it;
        continue;
      }
      reverse.erase(it->second);
      if (key.index > index) {
        --key.index;
        moved.emplace_back(key, it->second);
      }
      it = forward.erase(it);
    }
    for (const auto &[key, handle] : moved) {
      forward.emplace(key, handle);
      reverse.emplace(handle, key);
    }
  };
  bool barrier = draft.find(node)->is<ir::BarrierOp>();
  shift(pins, reversePins,
        [=](const PinKey &key) { return !key.output || barrier; });
  shift(linkIDs, reverseLinks, [](const LinkKey &) { return true; });
  if (diagnosticNode == node && diagnosticOperand) {
    if (*diagnosticOperand == index)
      diagnosticOperand.reset();
    else if (*diagnosticOperand > index)
      --*diagnosticOperand;
  }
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
  if (ImGui::MenuItem("Readback image"))
    append(prototype.readbackImage(image));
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
        for (auto parameter : contract.hostInputs) {
          switch (parameter) {
          case ir::HostValueKind::integer:
            inputs.push_back(prototype.integer(1));
            break;
          case ir::HostValueKind::format:
            inputs.push_back(format);
            break;
          case ir::HostValueKind::imageKind:
            inputs.push_back(extent.kind);
            break;
          case ir::HostValueKind::extent:
            inputs.push_back(extent.components);
            break;
          case ir::HostValueKind::readback:
            inputs.push_back(prototype.readbackImage(image));
            break;
          }
        }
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
} // namespace imvk::utils
