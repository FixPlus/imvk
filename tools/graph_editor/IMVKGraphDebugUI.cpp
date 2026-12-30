#include "IMVKGraphDebugUI.hpp"
#include "GraphLayout.hpp"
#include <algorithm>
#include <cfloat>
#include <charconv>
#include <cstdio>
#include <string_view>
#include <vulkan/vk_enum_string_helper.h>

namespace ed = ax::NodeEditor;
namespace imvk::utils {
namespace {
constexpr ImU32 errorColor = IM_COL32(255, 85, 85, 255);
constexpr ImU32 resourceColor = IM_COL32(80, 190, 220, 255);
const char *severityName(mlir::DiagnosticSeverity severity) {
  switch (severity) {
  case mlir::DiagnosticSeverity::Error:
    return "Error";
  case mlir::DiagnosticSeverity::Warning:
    return "Warning";
  case mlir::DiagnosticSeverity::Remark:
    return "Remark";
  case mlir::DiagnosticSeverity::Note:
    return "Note";
  }
  return "Diagnostic";
}
const char *kindName(graph::debug::NodeKind kind) {
  using K = graph::debug::NodeKind;
  switch (kind) {
  case K::source:
    return "Source";
  case K::allocation:
    return "Allocation";
  case K::barrier:
    return "Barrier";
  case K::transfer:
    return "Copy / conversion";
  case K::generated:
    return "Generated";
  }
  return "Operation";
}
ImU32 kindColor(graph::debug::NodeKind kind) {
  using K = graph::debug::NodeKind;
  switch (kind) {
  case K::source:
    return IM_COL32(48, 74, 102, 255);
  case K::allocation:
    return IM_COL32(35, 100, 100, 255);
  case K::barrier:
    return IM_COL32(150, 100, 35, 255);
  case K::transfer:
    return IM_COL32(110, 65, 145, 255);
  case K::generated:
    return IM_COL32(80, 85, 95, 255);
  }
  return 0;
}
void bytes(uint64_t value) {
  ImGui::Text("%.3f MiB\n%llu B", static_cast<double>(value) / 1048576,
              static_cast<unsigned long long>(value));
}
void splitter(const char *id, bool vertical, float &ratio, float full) {
  ImGui::InvisibleButton(id,
                         vertical ? ImVec2(6, -FLT_MIN) : ImVec2(-FLT_MIN, 6));
  if (ImGui::IsItemHovered() || ImGui::IsItemActive())
    ImGui::SetMouseCursor(vertical ? ImGuiMouseCursor_ResizeEW
                                   : ImGuiMouseCursor_ResizeNS);
  if (ImGui::IsItemActive() && full > 0) {
    auto delta =
        vertical ? ImGui::GetIO().MouseDelta.x : -ImGui::GetIO().MouseDelta.y;
    ratio = std::clamp(ratio + delta / full, .15F, .70F);
  }
  ImGui::GetWindowDrawList()->AddRectFilled(
      ImGui::GetItemRectMin(), ImGui::GetItemRectMax(),
      ImGui::GetColorU32(ImGui::IsItemActive() ? ImGuiCol_SeparatorActive
                                               : ImGuiCol_Separator));
}
std::optional<unsigned> operandIndex(const std::string &message) {
  // Only identify an exact pin if the diagnostic actually names an operand.
  auto offset = message.find("operand ");
  if (offset == std::string::npos)
    offset = message.find("operand #");
  if (offset == std::string::npos)
    return std::nullopt;
  offset += 8;
  if (offset < message.size() && message[offset] == '#')
    ++offset;
  unsigned value;
  auto result = std::from_chars(message.data() + offset,
                                message.data() + message.size(), value);
  return result.ec == std::errc{} ? std::optional(value) : std::nullopt;
}
} // namespace
GraphDiagnostic graphDiagnostic(mlir::Diagnostic &diagnostic,
                                const std::string &phase) {
  GraphDiagnostic result;
  result.phase = phase;
  result.severity = diagnostic.getSeverity();
  llvm::raw_string_ostream message(result.message), location(result.location);
  diagnostic.print(message);
  diagnostic.getLocation().print(location);
  result.source = graph::debug::sourceNode(diagnostic.getLocation());
  result.operand = operandIndex(result.message);
  return result;
}
GraphDebugUI::GraphDebugUI() {
  ed::Config config;
  config.SettingsFile = nullptr;
  compiledEditor = ed::CreateEditor(&config);
}
GraphDebugUI::~GraphDebugUI() { ed::DestroyEditor(compiledEditor); }
void GraphDebugUI::clearSelection() {
  selectedDiagnostic.reset();
  selectedOperation.reset();
  selectedSource = 0;
}
void GraphDebugUI::beginAttempt(graph::debug::Source source) {
  sourceIR = std::move(source);
  diagnostics.clear();
  clearSelection();
  setCompilation({});
  compilationMilliseconds = materializationMilliseconds = 0;
  status = "Compiling latest attempt";
}
void GraphDebugUI::setCompilation(graph::debug::Compilation compilation) {
  compiled = std::move(compilation);
  handles.clear();
  // Discard stale operation selection and IDs when the inspected plan changes.
  selectedOperation.reset();
  ed::DestroyEditor(compiledEditor);
  ed::Config config;
  config.SettingsFile = nullptr;
  compiledEditor = ed::CreateEditor(&config);
  uintptr_t id = 1;
  for (const auto &node : compiled.nodes) {
    Handles view{ed::NodeId(id++), {}, {}};
    for (size_t i = 0; i < node.inputs.size(); ++i)
      view.inputs.emplace_back(id++);
    for (size_t i = 0; i < node.outputs.size(); ++i)
      view.outputs.emplace_back(id++);
    handles.push_back(std::move(view));
  }
  layoutCompiled = true;
}
void GraphDebugUI::addDiagnostic(GraphDiagnostic diagnostic) {
  diagnostics.push_back(std::move(diagnostic));
  if (!selectedDiagnostic &&
      diagnostics.back().severity == mlir::DiagnosticSeverity::Error)
    selectDiagnostic(diagnostics.size() - 1);
}
void GraphDebugUI::selectDiagnostic(size_t index) {
  selectedDiagnostic = index;
  const auto &diagnostic = diagnostics[index];
  selectedSource = diagnostic.source;
  selectedOperation = diagnostic.operation;
  if (!selectedOperation && selectedSource)
    for (size_t i = 0; i < compiled.nodes.size(); ++i)
      if (compiled.nodes[i].source == selectedSource) {
        selectedOperation = i;
        break;
      }
  focusSource = selectedSource != 0;
  focusCompiled = selectedOperation.has_value();
  scrollSource = scrollCompiled = true;
  requestCodeTab = 0;
  requestGraphTab = 0;
  requestDiagnostics = true;
}
void GraphDebugUI::selectOperation(size_t index) {
  selectedOperation = index;
  selectedSource = compiled.nodes[index].source;
  selectedDiagnostic.reset();
  scrollSource = scrollCompiled = true;
  requestCodeTab = 1;
}
void GraphDebugUI::recordRuntime(const graph::RuntimeStatistics &statistics) {
  runtime = statistics;
  history.push_back({static_cast<float>(statistics.frameIntervalMilliseconds),
                     static_cast<float>(statistics.cpuMilliseconds),
                     static_cast<float>(statistics.allocations)});
  if (history.size() > 240)
    history.pop_front();
}
void GraphDebugUI::drawCode(const graph::debug::Source &source, bool final) {
  ImGui::PushID(final ? "compiled" : "source");
  if (ImGui::SmallButton("Copy IR"))
    ImGui::SetClipboardText(source.text.c_str());
  ImGui::PopID();
  unsigned selectedLine = 0;
  if (final && selectedOperation && *selectedOperation < compiled.nodes.size())
    selectedLine = compiled.nodes[*selectedOperation].position.line;
  else if (auto found = source.nodes.find(selectedSource);
           found != source.nodes.end())
    selectedLine = found->second.line;
  bool &scroll = final ? scrollCompiled : scrollSource;
  if (ImGui::BeginChild(final ? "Compiled code" : "Source code", ImVec2(0, 0),
                        ImGuiChildFlags_None,
                        ImGuiWindowFlags_HorizontalScrollbar)) {
    std::vector<std::string_view> lines;
    std::string_view remaining(source.text);
    while (!remaining.empty()) {
      auto end = remaining.find('\n');
      lines.push_back(remaining.substr(0, end));
      if (end == std::string_view::npos)
        break;
      remaining.remove_prefix(end + 1);
    }
    if (lines.empty())
      ImGui::TextDisabled("No IR available for this attempt.");
    if (scroll && selectedLine) {
      ImGui::SetScrollY((selectedLine - 1) *
                        ImGui::GetTextLineHeightWithSpacing());
      scroll = false;
    }
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(lines.size()));
    while (clipper.Step())
      for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
        ImGui::PushID(i);
        bool selected = static_cast<unsigned>(i + 1) == selectedLine;
        auto start = ImGui::GetCursorScreenPos();
        if (selected)
          ImGui::GetWindowDrawList()->AddRectFilled(
              start,
              ImVec2(start.x +
                         (std::max)(ImGui::GetContentRegionAvail().x, 600.0F),
                     start.y + ImGui::GetTextLineHeightWithSpacing()),
              IM_COL32(110, 50, 35, 160));
        ImGui::TextDisabled("%5d", i + 1);
        ImGui::SameLine();
        ImGui::TextUnformatted(lines[i].data(),
                               lines[i].data() + lines[i].size());
        if (ImGui::IsItemClicked()) {
          if (final) {
            for (size_t n = 0; n < compiled.nodes.size(); ++n)
              if (compiled.nodes[n].position.line ==
                  static_cast<unsigned>(i + 1)) {
                selectOperation(n);
                focusCompiled = true;
                requestGraphTab = 1;
                break;
              }
          } else
            for (auto &[id, pos] : source.nodes)
              if (pos.line == static_cast<unsigned>(i + 1)) {
                clearSelection();
                selectedSource = id;
                focusSource = true;
                requestGraphTab = 0;
                break;
              }
        }
        ImGui::PopID();
      }
  }
  ImGui::EndChild();
}
void GraphDebugUI::drawCompiled() {
  ImGui::TextDisabled("Read only | blue: source | teal: storage | amber: "
                      "barrier | purple: transfer");
  ImGui::TextDisabled("Image edges carry physical storage IDs [S#].");
  ed::SetCurrentEditor(compiledEditor);
  ed::Begin("Compiled graph", ImVec2(0, 0));
  std::vector<std::vector<bool>> linkedInputs, linkedOutputs;
  for (const auto &node : compiled.nodes) {
    linkedInputs.emplace_back(node.inputs.size(), false);
    linkedOutputs.emplace_back(node.outputs.size(), false);
  }
  for (const auto &edge : compiled.edges) {
    linkedInputs[edge.consumer][edge.operand] = true;
    linkedOutputs[edge.producer][edge.result] = true;
  }
  for (size_t i = 0; i < compiled.nodes.size(); ++i) {
    const auto &node = compiled.nodes[i];
    const auto &view = handles[i];
    bool error = selectedDiagnostic &&
                 ((selectedOperation && *selectedOperation == i) ||
                  (selectedSource && selectedSource == node.source));
    auto title = std::to_string(i) + ": " + node.operation;
    auto description = std::string(kindName(node.kind)) +
                       (node.inserted ? " (inserted)" : "") + " | source " +
                       std::to_string(node.source);
    float width = (std::max)(ImGui::CalcTextSize(title.c_str()).x,
                             ImGui::CalcTextSize(description.c_str()).x);
    auto rows = (std::max)(node.inputs.size(), node.outputs.size());
    for (size_t p = 0; p < rows; ++p) {
      float in =
          p < node.inputs.size() ? graphPinWidth(node.inputs[p].label) : 0;
      float out =
          p < node.outputs.size() ? graphPinWidth(node.outputs[p].label) : 0;
      width = (std::max)(width,
                         in + out + (in && out ? ImGui::GetFontSize() * 2 : 0));
    }
    ed::PushStyleVar(ed::StyleVar_NodePadding, ImVec4(8, 4, 8, 8));
    if (error) {
      ed::PushStyleColor(ed::StyleColor_NodeBorder, ImColor(errorColor));
      ed::PushStyleVar(ed::StyleVar_NodeBorderWidth, 3.0F);
    }
    ed::BeginNode(view.node);
    float origin = ImGui::GetCursorPosX();
    auto start = ImGui::GetCursorScreenPos();
    ImGui::TextUnformatted(title.c_str());
    ImGui::SameLine(0, 0);
    ImGui::Dummy(
        ImVec2((std::max)(0.0F, width - ImGui::CalcTextSize(title.c_str()).x),
               ImGui::GetTextLineHeight()));
    auto titleEnd = ImGui::GetItemRectMax();
    ImGui::Dummy(ImVec2(0, 4));
    ImGui::TextDisabled("%s", description.c_str());
    for (size_t p = 0; p < rows; ++p) {
      float y = ImGui::GetCursorPosY();
      if (p < node.inputs.size()) {
        ImGui::SetCursorPosX(origin);
        ed::BeginPin(view.inputs[p], ed::PinKind::Input);
        ed::PinPivotAlignment(ImVec2(0, .5F));
        ed::PinPivotSize(ImVec2(0, 0));
        drawPinIcon(pinIconStyle(node.inputs[p].kind), linkedInputs[i][p],
                    error);
        ImGui::SameLine(0, ImGui::GetStyle().ItemInnerSpacing.x);
        ImGui::TextUnformatted(node.inputs[p].label.c_str());
        ed::EndPin();
      }
      if (p < node.outputs.size()) {
        ImGui::SetCursorPos(
            ImVec2(origin + width - graphPinWidth(node.outputs[p].label), y));
        ed::BeginPin(view.outputs[p], ed::PinKind::Output);
        ed::PinPivotAlignment(ImVec2(1, .5F));
        ed::PinPivotSize(ImVec2(0, 0));
        ImGui::TextUnformatted(node.outputs[p].label.c_str());
        ImGui::SameLine(0, ImGui::GetStyle().ItemInnerSpacing.x);
        drawPinIcon(pinIconStyle(node.outputs[p].kind), linkedOutputs[i][p],
                    error);
        ed::EndPin();
      }
    }
    ed::EndNode();
    auto *draw = ed::GetNodeBackgroundDrawList(view.node);
    draw->AddRectFilled(
        ImVec2(start.x - 8, start.y - 4),
        ImVec2(titleEnd.x + 8, titleEnd.y + 4),
        error ? IM_COL32(135, 40, 40, 255) : kindColor(node.kind),
        ed::GetStyle().NodeRounding, ImDrawFlags_RoundCornersTop);
    if (error) {
      ed::PopStyleVar();
      ed::PopStyleColor();
    }
    ed::PopStyleVar();
  }
  uintptr_t linkID = handles.empty() ? 1
                                     : handles.back().node.Get() +
                                           handles.back().inputs.size() +
                                           handles.back().outputs.size() + 1;
  for (const auto &edge : compiled.edges) {
    auto storage = compiled.nodes[edge.producer].outputs[edge.result].storage;
    bool affected = selectedOperation && (*selectedOperation == edge.consumer ||
                                          *selectedOperation == edge.producer);
    auto color = selectedDiagnostic && affected ? errorColor
                 : storage                      ? resourceColor
                                                : IM_COL32(155, 155, 160, 180);
    ed::Link(ed::LinkId(linkID++), handles[edge.producer].outputs[edge.result],
             handles[edge.consumer].inputs[edge.operand], ImColor(color),
             affected ? 3.0F : 1.5F);
  }
  // No BeginCreate/BeginDelete or editable widgets: navigation/selection only.
  if (layoutCompiled) {
    std::vector<LayoutNode> nodes;
    std::vector<LayoutEdge> edges;
    bool measured = true;
    for (size_t i = 0; i < handles.size(); ++i) {
      auto size = ed::GetNodeSize(handles[i].node);
      measured &= size.x > 0 && size.y > 0;
      nodes.push_back({i + 1, size.x, size.y,
                       isLayoutAuxiliary(compiled.nodes[i].operation)});
    }
    for (auto edge : compiled.edges)
      edges.push_back({edge.producer, edge.consumer});
    if (measured) {
      auto screen = ed::GetScreenSize();
      auto positions =
          compiledLayout == GraphLayoutAlgorithm::compact
              ? compactGraphLayout(nodes, edges,
                                   screen.x / (std::max)(screen.y, 1.F))
              : originalGraphLayout(nodes, edges, GraphLayoutView::compiled);
      for (size_t i = 0; i < handles.size(); ++i)
        ed::SetNodePosition(handles[i].node, {positions[i].x, positions[i].y});
      layoutCompiled = false;
      fitCompiled = true;
    }
  }
  if (fitCompiled) {
    ed::NavigateToContent(0);
    fitCompiled = false;
  }
  if (focusCompiled && selectedOperation &&
      *selectedOperation < handles.size()) {
    ed::SelectNode(handles[*selectedOperation].node);
    ed::NavigateToSelection();
    focusCompiled = false;
  }
  ed::NodeId selected;
  if (ed::GetSelectedNodes(&selected, 1) == 1)
    for (size_t i = 0; i < handles.size(); ++i)
      if (handles[i].node == selected && selectedOperation != i) {
        selectOperation(i);
        break;
      }
  ed::End();
  auto hovered = ed::GetHoveredPin();
  if (hovered) {
    const graph::debug::Pin *pin = nullptr;
    for (size_t i = 0; i < handles.size() && !pin; ++i) {
      for (size_t p = 0; p < handles[i].inputs.size(); ++p)
        if (handles[i].inputs[p] == hovered)
          pin = &compiled.nodes[i].inputs[p];
      for (size_t p = 0; p < handles[i].outputs.size(); ++p)
        if (handles[i].outputs[p] == hovered)
          pin = &compiled.nodes[i].outputs[p];
    }
    if (pin)
      drawGraphPinTooltip(*pin);
  }
  ed::SetCurrentEditor(nullptr);
}
void GraphDebugUI::drawDiagnostics() {
  ImGui::TextWrapped("%s", status.c_str());
  ImGui::TextDisabled("Select a diagnostic to focus its code and graph. Global "
                      "errors have no node.");
  for (size_t i = 0; i < diagnostics.size(); ++i) {
    const auto &diagnostic = diagnostics[i];
    ImGui::PushID(static_cast<int>(i));
    if (diagnostic.severity == mlir::DiagnosticSeverity::Error)
      ImGui::PushStyleColor(ImGuiCol_Text, errorColor);
    auto label = std::string(severityName(diagnostic.severity)) + " | " +
                 diagnostic.phase;
    auto found = sourceIR.nodes.find(diagnostic.source);
    if (found != sourceIR.nodes.end())
      label += " | source:" + std::to_string(found->second.line) + ":" +
               std::to_string(found->second.column);
    if (diagnostic.operation && *diagnostic.operation < compiled.nodes.size())
      label +=
          " | compiled:" +
          std::to_string(compiled.nodes[*diagnostic.operation].position.line);
    if (diagnostic.source)
      label += " | node " + std::to_string(diagnostic.source);
    if (ImGui::Selectable(label.c_str(), selectedDiagnostic == i))
      selectDiagnostic(i);
    if (diagnostic.severity == mlir::DiagnosticSeverity::Error)
      ImGui::PopStyleColor();
    ImGui::TextWrapped("%s", diagnostic.message.c_str());
    if (!diagnostic.location.empty())
      ImGui::TextDisabled("%s", diagnostic.location.c_str());
    ImGui::Separator();
    ImGui::PopID();
  }
}
void GraphDebugUI::drawCompilation() {
  ImGui::Text("Latest attempt | compilation %.3f ms | materialization %.3f ms",
              compilationMilliseconds, materializationMilliseconds);
  ImGui::Text("%zu operations | %zu image SSA values | %zu storage slots",
              compiled.nodes.size(), compiled.images,
              compiled.resources.size());
  ImGui::Text("%zu barriers | %zu copies | %zu blits / conversions",
              compiled.barriers, compiled.copies, compiled.blits);
  ImGui::TextUnformatted("Known owned image payload (one copy per storage):");
  ImGui::SameLine();
  bytes(compiled.knownOwnedBytes);
  ImGui::TextWrapped(
      "%zu owned slots have unknown size. Estimates exclude allocator padding, "
      "frames-in-flight copies and external swapchain memory.",
      compiled.unknownOwnedResources);
  if (ImGui::BeginTable("Static resources", 5,
                        ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
                            ImGuiTableFlags_Resizable)) {
    for (auto title :
         {"Storage", "Ownership", "Metadata", "Payload estimate", "Usage"})
      ImGui::TableSetupColumn(title);
    ImGui::TableHeadersRow();
    for (const auto &resource : compiled.resources) {
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::Text("S%lld", static_cast<long long>(resource.id));
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(resource.external ? "External swapchain"
                                               : "Owned");
      ImGui::TableNextColumn();
      ImGui::TextWrapped("%s", resource.description.c_str());
      ImGui::TableNextColumn();
      if (resource.estimatedBytes)
        bytes(*resource.estimatedBytes);
      else
        ImGui::TextDisabled("Unknown / dynamic");
      ImGui::TableNextColumn();
      ImGui::TextWrapped("%s",
                         string_VkImageUsageFlags(resource.usage).c_str());
    }
    ImGui::EndTable();
  }
  if (ImGui::TreeNode("Operation counts")) {
    for (const auto &[name, count] : compiled.operations)
      ImGui::Text("%s: %zu", name.c_str(), count);
    ImGui::TreePop();
  }
}
void GraphDebugUI::drawRuntime() {
  ImGui::Checkbox("Collect CPU stage timings", &profiling);
  ImGui::TextDisabled(
      "CPU recording, host callbacks and submission waits. GPU execution "
      "timing is not measured.");
  ImGui::Text(
      "Frame interval %.3f ms | CPU execution %.3f ms | %s execution %llu",
      runtime.frameIntervalMilliseconds, runtime.cpuMilliseconds,
      runtime.succeeded ? "recorded" : "failed",
      static_cast<unsigned long long>(runtime.frame));
  ImGui::Text("Early submissions %llu | final tail %s",
              static_cast<unsigned long long>(runtime.acceptedBatchCount),
              runtime.finalTailRecorded ? "recorded" : "empty");
  ImGui::Text("Submit %.3f ms | wait %.3f ms | host %.3f ms",
              runtime.submitMilliseconds, runtime.waitMilliseconds,
              runtime.hostMilliseconds);
  ImGui::TextUnformatted("Live readback staging:");
  ImGui::SameLine();
  bytes(runtime.stagingLiveBytes);
  ImGui::Text("This frame: %llu allocations, %llu replacements",
              static_cast<unsigned long long>(runtime.allocations),
              static_cast<unsigned long long>(runtime.reallocations));
  ImGui::TextUnformatted("Live owned allocations:");
  ImGui::SameLine();
  bytes(runtime.liveBytes);
  ImGui::TextUnformatted("Peak observed at frame end:");
  ImGui::SameLine();
  bytes(runtime.peakBytes);
  ImGui::TextWrapped("Allocator bytes include all frames-in-flight copies and "
                     "deferred image destruction for this runtime. "
                     "External swapchain, callbacks' private resources, views "
                     "and allocator reserved block space are excluded.");
  if (!history.empty()) {
    std::vector<float> intervals, recording, allocations;
    for (const auto &sample : history) {
      intervals.push_back(sample.interval);
      recording.push_back(sample.recording);
      allocations.push_back(sample.allocations);
    }
    ImGui::PlotLines("Frame interval (ms)", intervals.data(),
                     static_cast<int>(intervals.size()), 0, nullptr, 0, FLT_MAX,
                     ImVec2(0, 45));
    ImGui::PlotLines("CPU execution (ms)", recording.data(),
                     static_cast<int>(recording.size()), 0, nullptr, 0, FLT_MAX,
                     ImVec2(0, 45));
    ImGui::PlotHistogram("Allocations / frame", allocations.data(),
                         static_cast<int>(allocations.size()), 0, nullptr, 0,
                         FLT_MAX, ImVec2(0, 35));
  }
  if (ImGui::BeginTable("Live resources", 5,
                        ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
                            ImGuiTableFlags_Resizable)) {
    for (auto title : {"Storage", "Actual metadata", "Live copies / bytes",
                       "Total allocations / replacements", "Peak bytes"})
      ImGui::TableSetupColumn(title);
    ImGui::TableHeadersRow();
    for (const auto &resource : runtime.resources) {
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::Text("S%lld%s", static_cast<long long>(resource.storage),
                  resource.external ? " (external)" : "");
      ImGui::TableNextColumn();
      ImGui::Text("%u x %u x %u, %s\n%u layers, %u mips", resource.extent[0],
                  resource.extent[1], resource.extent[2],
                  string_VkFormat(static_cast<VkFormat>(resource.format)),
                  resource.layers, resource.mips);
      ImGui::TableNextColumn();
      ImGui::Text("%llu copies",
                  static_cast<unsigned long long>(resource.liveAllocations));
      bytes(resource.liveBytes);
      ImGui::TableNextColumn();
      ImGui::Text("%llu / %llu",
                  static_cast<unsigned long long>(resource.allocations),
                  static_cast<unsigned long long>(resource.reallocations));
      ImGui::TableNextColumn();
      bytes(resource.peakBytes);
    }
    ImGui::EndTable();
  }
  if (runtime.stagesMeasured &&
      ImGui::BeginTable("CPU stages", 3,
                        ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
                            ImGuiTableFlags_Resizable)) {
    for (auto title : {"Compiled operation", "Source node", "CPU milliseconds"})
      ImGui::TableSetupColumn(title);
    ImGui::TableHeadersRow();
    for (const auto &stage : runtime.stages) {
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::Text("%zu: %s", stage.operation, stage.name.c_str());
      ImGui::TableNextColumn();
      ImGui::Text("%llu", static_cast<unsigned long long>(stage.source));
      ImGui::TableNextColumn();
      ImGui::Text("%.4f", stage.cpuMilliseconds);
    }
    ImGui::EndTable();
  }
}
bool GraphDebugUI::drawPanels(GraphEditorUI &ui, ed::EditorContext *editor,
                              const std::function<void()> &preview,
                              const std::function<void()> &toolbar,
                              const std::function<void()> &previewControls) {
  // Keep the source preference when imports replace its disposable UI object.
  ui.setLayoutAlgorithm(sourceLayout);
  // Materialization (including swapchain resize) recreates the GUI context.
  // Keep the user's tabs in the workspace, outside that disposable context.
  bool restoreTabs = ImGui::GetFrameCount() == 1;
  int inspectorTab = requestDiagnostics ? 0
                     : restoreTabs      ? activeInspectorTab
                                        : -1;
  if (restoreTabs) {
    if (requestCodeTab < 0)
      requestCodeTab = activeCodeTab;
    if (requestGraphTab < 0)
      requestGraphTab = activeGraphTab;
  }
  bool edited = false;
  auto available = ImGui::GetContentRegionAvail();
  float top = (std::max)(1.0F, available.y * (1 - bottomRatio) - 6);
  if (ImGui::BeginChild("Editor upper panels", ImVec2(0, top))) {
    float width = (std::max)(1.0F, ImGui::GetContentRegionAvail().x - 14);
    if (ImGui::BeginChild("Code panel", ImVec2(width * sourceRatio, 0),
                          ImGuiChildFlags_Borders)) {
      if (ImGui::BeginTabBar("IR tabs")) {
        if (ImGui::BeginTabItem(
                "Source MLIR", nullptr,
                requestCodeTab == 0 ? ImGuiTabItemFlags_SetSelected : 0)) {
          if (requestCodeTab == 0)
            requestCodeTab = -1;
          activeCodeTab = 0;
          drawCode(sourceIR, false);
          ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem(
                "Compiled MLIR", nullptr,
                requestCodeTab == 1 ? ImGuiTabItemFlags_SetSelected : 0)) {
          if (requestCodeTab == 1)
            requestCodeTab = -1;
          activeCodeTab = 1;
          drawCode(compiled.ir, true);
          ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
      }
    }
    ImGui::EndChild();
    ImGui::SameLine(0, 4);
    splitter("Source divider", true, sourceRatio, width);
    ImGui::SameLine(0, 4);
    if (ImGui::BeginChild("Graph panel", ImVec2(0, 0),
                          ImGuiChildFlags_Borders)) {
      float footer = ImGui::GetFrameHeightWithSpacing();
      if (ImGui::BeginChild("Graph views", ImVec2(0, -footer))) {
        if (ImGui::BeginTabBar("Graph tabs")) {
          if (ImGui::BeginTabItem(
                  "Editable source", nullptr,
                  requestGraphTab == 0 ? ImGuiTabItemFlags_SetSelected : 0)) {
            if (requestGraphTab == 0)
              requestGraphTab = -1;
            activeGraphTab = 0;
            ed::SetCurrentEditor(editor);
            if (selectedDiagnostic && selectedSource)
              ui.highlight(selectedSource,
                           diagnostics[*selectedDiagnostic].operand);
            else
              ui.highlight(0);
            ed::Begin("MLIR graph", ImVec2(0, 0));
            if (ui.draw()) {
              status = "Draft changed; diagnostics and compiled graph refer to "
                       "the last Apply.";
              clearSelection();
              // The caller observes this through the existing draw return path.
              edited = true;
            }
            if (focusSource) {
              ui.focus(selectedSource);
              focusSource = false;
            }
            ed::End();
            ui.drawTooltips();
            ed::SetCurrentEditor(nullptr);
            ImGui::EndTabItem();
          }
          if (ImGui::BeginTabItem(
                  "Compiled graph", nullptr,
                  requestGraphTab == 1 ? ImGuiTabItemFlags_SetSelected : 0)) {
            if (requestGraphTab == 1)
              requestGraphTab = -1;
            activeGraphTab = 1;
            drawCompiled();
            ImGui::EndTabItem();
          }
          if (ImGui::BeginTabItem(
                  "Scene preview", nullptr,
                  requestGraphTab == 2 ? ImGuiTabItemFlags_SetSelected : 0)) {
            if (requestGraphTab == 2)
              requestGraphTab = -1;
            activeGraphTab = 2;
            if (preview)
              preview();
            else
              ImGui::TextDisabled("No exported or presented image");
            ImGui::EndTabItem();
          }
          ImGui::EndTabBar();
        }
      }
      ImGui::EndChild();
      if (toolbar) {
        toolbar();
        ImGui::SameLine();
      }
      if (activeGraphTab == 2) {
        if (previewControls)
          previewControls();
      } else {
        if (ImGui::Button("Untangle")) {
          if (activeGraphTab == 0)
            ui.untangle();
          else
            layoutCompiled = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("Fit")) {
          if (activeGraphTab == 0)
            ui.fit();
          else
            fitCompiled = true;
        }
        ImGui::SameLine();
        auto &algorithm = activeGraphTab == 0 ? sourceLayout : compiledLayout;
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 8);
        if (ImGui::BeginCombo("Layout",
                              algorithm == GraphLayoutAlgorithm::compact
                                  ? "Compact"
                                  : "Original")) {
          for (auto value : {GraphLayoutAlgorithm::compact,
                             GraphLayoutAlgorithm::original}) {
            if (ImGui::Selectable(value == GraphLayoutAlgorithm::compact
                                      ? "Compact"
                                      : "Original",
                                  algorithm == value) &&
                algorithm != value) {
              algorithm = value;
              if (activeGraphTab == 0)
                ui.setLayoutAlgorithm(value);
              else
                layoutCompiled = true;
            }
          }
          ImGui::EndCombo();
        }
      }
    }
    ImGui::EndChild();
  }
  ImGui::EndChild();
  splitter("Inspector divider", false, bottomRatio, available.y);
  if (ImGui::BeginChild("Debug inspector", ImVec2(0, 0),
                        ImGuiChildFlags_Borders)) {
    if (ImGui::BeginTabBar("Inspector tabs")) {
      if (ImGui::BeginTabItem("Diagnostics", nullptr,
                              inspectorTab == 0 ? ImGuiTabItemFlags_SetSelected
                                                : 0)) {
        requestDiagnostics = false;
        activeInspectorTab = 0;
        drawDiagnostics();
        ImGui::EndTabItem();
      }
      if (ImGui::BeginTabItem("Compilation / resources", nullptr,
                              inspectorTab == 1 ? ImGuiTabItemFlags_SetSelected
                                                : 0)) {
        activeInspectorTab = 1;
        drawCompilation();
        ImGui::EndTabItem();
      }
      if (ImGui::BeginTabItem("Runtime", nullptr,
                              inspectorTab == 2 ? ImGuiTabItemFlags_SetSelected
                                                : 0)) {
        activeInspectorTab = 2;
        drawRuntime();
        ImGui::EndTabItem();
      }
      if (ImGui::BeginTabItem("Selected operation", nullptr,
                              inspectorTab == 3 ? ImGuiTabItemFlags_SetSelected
                                                : 0)) {
        activeInspectorTab = 3;
        if (selectedOperation && *selectedOperation < compiled.nodes.size()) {
          const auto &node = compiled.nodes[*selectedOperation];
          ImGui::Text("Compiled operation %zu | source node %llu | line %u:%u",
                      *selectedOperation,
                      static_cast<unsigned long long>(node.source),
                      node.position.line, node.position.column);
          ImGui::TextWrapped("%s", node.detail.c_str());
        } else
          ImGui::TextDisabled("Select a compiled node or diagnostic.");
        ImGui::EndTabItem();
      }
      ImGui::EndTabBar();
    }
  }
  ImGui::EndChild();
  return edited;
}
} // namespace imvk::utils
