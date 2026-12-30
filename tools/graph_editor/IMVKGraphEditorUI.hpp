#pragma once
#include "GraphLayout.hpp"

// Example-private presentation. Neither ImGui nor node-editor is an SDK API.
#include "imvk/graph/Support/Debug.hpp"
#include "imvk/graph/Support/Draft.hpp"
#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <string>

// X11 callers can define None, which collides with node-editor's enum.
#pragma push_macro("None")
#undef None
#include <imgui.h>
#include <imgui_node_editor.h>
#pragma pop_macro("None")

namespace imvk::utils {
enum class PinIconShape { circle, square, diamond, roundSquare, triangle };
struct PinIconStyle {
  PinIconShape shape;
  ImU32 color;
};
PinIconStyle pinIconStyle(mlir::Type type);
PinIconStyle pinIconStyle(graph::debug::ValueKind kind);
float graphPinWidth(const std::string &label);
void drawPinIcon(PinIconStyle style, bool connected, bool error = false);
void drawGraphPinTooltip(const graph::debug::Pin &pin);
// Always pair with ImGui::End(), including when this returns false.
bool beginGraphEditorHost();

class GraphEditorUITestAccess;
class GraphEditorUI {
public:
  using EditorID = ir::editor::EditorID;
  using Choices = std::map<std::string, ir::WorkloadContract>;
  GraphEditorUI(ir::editor::GraphDraft &draft, const Choices &choices)
      : draft(draft), choices(choices) {}
  // Called inside ed::Begin/End, with the intended editor current.
  bool draw();
  // Called after ed::End(), before clearing the current editor, in screen
  // space.
  void drawTooltips();
  void untangle() {
    positioned.clear();
    navigate = true;
  }
  void fit() { navigate = true; }
  GraphLayoutAlgorithm layoutAlgorithm() const { return algorithm; }
  void setLayoutAlgorithm(GraphLayoutAlgorithm value) {
    if (algorithm == value)
      return;
    algorithm = value;
    untangle();
  }
  bool focus(EditorID id);
  void highlight(EditorID id, std::optional<unsigned> operand = std::nullopt) {
    diagnosticNode = id;
    diagnosticOperand = operand;
  }

private:
  friend class GraphEditorUITestAccess;
  struct PinKey {
    EditorID node;
    bool output;
    unsigned index;
    auto operator<=>(const PinKey &) const = default;
  };
  struct LinkKey {
    EditorID node;
    unsigned index;
    auto operator<=>(const LinkKey &) const = default;
  };
  struct Popup {
    ImVec2 min{}, max{};
    bool requested = false;
    std::array<char, 128> filter{};
    unsigned image = 0;
    bool sourceLayout = true;
  };
  struct OutputEdit {
    std::string source;
    std::vector<char> buffer;
    bool invalid = false;
  };
  ir::editor::GraphDraft &draft;
  const Choices &choices;
  // One monotonically allocated namespace: node-editor hashes raw handles
  // without their C++ kind when emitting its ImGui hit targets.
  uintptr_t nextID = 1;
  std::map<EditorID, uintptr_t> nodes;
  std::map<uintptr_t, EditorID> reverseNodes;
  std::map<PinKey, uintptr_t> pins;
  std::map<uintptr_t, PinKey> reversePins;
  std::map<LinkKey, uintptr_t> linkIDs;
  std::map<uintptr_t, LinkKey> reverseLinks;
  std::set<EditorID> positioned;
  std::map<EditorID, Popup> popups;
  std::map<uintptr_t, OutputEdit> outputEdits;
  ImVec2 createPosition{};
  bool navigate = true, edited = false, outputNameHovered = false;
  GraphLayoutAlgorithm algorithm = GraphLayoutAlgorithm::compact;
  EditorID diagnosticNode = 0;
  std::optional<EditorID> titleHovered;
  std::optional<unsigned> diagnosticOperand;
  std::optional<ir::editor::DraftPin> draggedOutput;
  std::optional<ir::editor::DraftPin> pressedOutput;
  mlir::Type previewInputType(const ir::editor::DraftNode &node) const;
  void disconnect(EditorID node, unsigned index);
  bool pinError(EditorID id, bool output, unsigned index) const;
  uintptr_t allocate();
  ax::NodeEditor::NodeId nodeID(EditorID id);
  uintptr_t pin(EditorID node, bool output, unsigned index);
  uintptr_t link(EditorID node, unsigned index);
  bool connected(EditorID node, unsigned result) const;
  std::string pinLabel(const ir::editor::DraftNode &node, bool output,
                       unsigned index) const;
  void widget(ir::editor::DraftNode &node, float width);
  void returnInput(const ir::editor::DraftNode &node, unsigned index,
                   float width);
  void popup(ir::editor::DraftNode &node);
  void drawNode(const ir::editor::DraftNode &node);
  void layout();
  void links();
  void createMenu();
  void place(EditorID id);
};
} // namespace imvk::utils
