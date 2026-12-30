#pragma once
#include "IMVKGraphEditorUI.hpp"
#include "imvk/graph/Support/Debug.hpp"
#include "imvk/graph/Support/Statistics.hpp"
#include <deque>
#include <functional>
#include <mlir/IR/Diagnostics.h>

namespace imvk::utils {
struct GraphDiagnostic {
  std::string phase, message, location;
  mlir::DiagnosticSeverity severity = mlir::DiagnosticSeverity::Error;
  uint64_t source = 0;
  std::optional<unsigned> operand;
  std::optional<size_t> operation;
};
GraphDiagnostic graphDiagnostic(mlir::Diagnostic &diagnostic,
                                const std::string &phase);

// Example-only UI. Inspection owns detached data, never mutable compiled IR.
class GraphDebugUI {
public:
  GraphDebugUI();
  ~GraphDebugUI();
  GraphDebugUI(const GraphDebugUI &) = delete;
  GraphDebugUI &operator=(const GraphDebugUI &) = delete;
  void beginAttempt(graph::debug::Source source);
  void setSource(graph::debug::Source source) { sourceIR = std::move(source); }
  void setCompilation(graph::debug::Compilation compilation);
  void addDiagnostic(GraphDiagnostic diagnostic);
  void recordRuntime(const graph::RuntimeStatistics &statistics);
  bool drawPanels(GraphEditorUI &ui, ax::NodeEditor::EditorContext *editor,
                  const std::function<void()> &preview = {},
                  const std::function<void()> &toolbar = {},
                  const std::function<void()> &previewControls = {});
  void clearSelection();
  bool profiling = true;
  double compilationMilliseconds = 0, materializationMilliseconds = 0;
  std::string status = "Preparing graph";

private:
  friend class GraphDebugUITestAccess;
  struct Handles {
    ax::NodeEditor::NodeId node;
    std::vector<ax::NodeEditor::PinId> inputs, outputs;
  };
  ax::NodeEditor::EditorContext *compiledEditor = nullptr;
  graph::debug::Source sourceIR;
  graph::debug::Compilation compiled;
  std::vector<Handles> handles;
  std::vector<GraphDiagnostic> diagnostics;
  std::optional<size_t> selectedDiagnostic, selectedOperation;
  uint64_t selectedSource = 0;
  bool focusSource = false, focusCompiled = false, layoutCompiled = true;
  bool fitCompiled = true;
  bool scrollSource = false, scrollCompiled = false;
  int requestCodeTab = -1, requestGraphTab = -1;
  int activeCodeTab = 0, activeGraphTab = 0, activeInspectorTab = 0;
  GraphLayoutAlgorithm sourceLayout = GraphLayoutAlgorithm::compact;
  GraphLayoutAlgorithm compiledLayout = GraphLayoutAlgorithm::compact;
  bool requestDiagnostics = false;
  float sourceRatio = .32F, bottomRatio = .30F;
  graph::RuntimeStatistics runtime;
  struct FrameSample {
    float interval, recording, allocations;
  };
  std::deque<FrameSample> history;
  void selectDiagnostic(size_t index);
  void selectOperation(size_t index);
  void drawCode(const graph::debug::Source &source, bool final);
  void drawCompiled();
  void drawDiagnostics();
  void drawCompilation();
  void drawRuntime();
};
} // namespace imvk::utils
