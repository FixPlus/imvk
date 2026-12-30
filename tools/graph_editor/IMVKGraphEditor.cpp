#include "IMVKGraphEditor.hpp"
#include "IMVKGraphDebugUI.hpp"
#include "IMVKGraphEditorUI.hpp"
#include "IMVKGraphFileDialog.hpp"
#include "IMVKGraphSource.hpp"
#include "imvk/graph/WorkloadRegistry.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/Support/Draft.hpp"
#include "imvk/graph/Transforms/Storage.hpp"
#include <imgui_node_editor.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/Diagnostics.h>

#include <chrono>
#include <map>

namespace ed = ax::NodeEditor;
namespace imvk::utils {
namespace {
class SurfaceFormatContext final : public graph::MatHostContext {
public:
  explicit SurfaceFormatContext(GraphicsEngine &engine) : m_engine(engine) {}
  void onHost(const Frame &, std::span<graph::HostValue> results) override {
    results[0] = m_engine.swapchain().get().images().front().fullInfo().format;
  }

private:
  GraphicsEngine &m_engine;
};

graph::RuntimeError editorError(std::string message) {
  return {graph::RuntimeError::Code::invalidWorkflow, std::move(message)};
}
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
ir::ExternOp declaration(mlir::ModuleOp module, llvm::StringRef name,
                         const ir::WorkloadContract &contract) {
  if (auto existing = module.lookupSymbol<ir::ExternOp>(name)) {
    auto current = ir::readContract(existing);
    if (mlir::succeeded(current) && *current == contract)
      return existing;
    throw editorError("incompatible editor workload declaration: @" +
                      name.str());
  }
  if (module.lookupSymbol(name))
    throw editorError("editor workload name is already in use: @" + name.str());
  ir::GraphBuilder prototype(*module.getContext());
  auto created = prototype.declareWorkload(name, contract);
  if (mlir::failed(created))
    throw editorError("invalid editor workload: @" + name.str());
  auto *copy = (*created)->clone();
  module.getBody()->push_front(copy);
  return mlir::cast<ir::ExternOp>(copy);
}
mlir::Operation *call(mlir::OpBuilder &builder, mlir::Location location,
                      ir::ExternOp external, mlir::ValueRange operands) {
  auto contract = ir::readContract(external);
  if (mlir::failed(contract))
    throw editorError("invalid editor workload contract");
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
  const RuntimeEnvironment &environment;
  ir::editor::GraphDraft draft;
  graph::WorkloadRegistry registry;
  std::map<std::string, ir::WorkloadContract> choices;
  graph::Scene guiPreview, guiEmpty;
  Editor editor = makeEditor();
  std::unique_ptr<graph::Runtime> active, candidate;
  std::unique_ptr<graph::Runtime> recovery;
  std::string diagnostics, sourceText, finalText, pendingSource, pendingFinal;
  std::unique_ptr<GraphEditorUI> ui =
      std::make_unique<GraphEditorUI>(draft, choices);
  GraphDebugUI debugUI;
  GraphFileDialog fileDialog;
  std::filesystem::path sourceFile;
  std::optional<std::filesystem::path> selectedFile;
  std::string fileError;
  bool dirty = false, requested = false, showOriginal = false,
       activeOriginal = false;
  bool candidateOriginal = false, switchKeyDown = false;
  bool linearPreview = true;
  std::string previewOutput = "color";
  bool activeFailed = false;
  VkImageUsageFlags recoveryUsage = 0;
  VkImageUsageFlags activeUsage, savedUsage;
  std::optional<std::pair<EditorID, DraftPin>> validationDisconnected;
  unsigned validationPromotions = 0;
  unsigned validationFailures = 0;
  unsigned validationRecoveryFrames = 0;
  uint64_t revision = 0, candidateRevision = 0;
  bool injectFailure = false;
  std::optional<ir::WorkloadContract> validationSceneContract;
  std::optional<std::pair<EditorID, mlir::FlatSymbolRefAttr>> validationScene;
  void changed() {
    dirty = true;
    ++revision;
  }

  Impl(const RuntimeEnvironment &env, mlir::ModuleOp source,
       const SceneTable &scenes, const ComputeContextTable &computes,
       const std::map<std::string, graph::WorkloadRegistry::Record> &workloads)
      : environment(env), draft(source),
        activeUsage(env.engine().swapchainUsage()), savedUsage(activeUsage) {
    auto gui = [this](GraphScene &scene, const Frame &) { onGui(scene); };
    guiPreview = GraphScene::get(gui);
    guiEmpty = GraphScene::get(gui, false);
    registry.setScene("scene.graph_gui", guiPreview);
    registry.setScene("scene.graph_gui_empty", guiEmpty);
    graph::HostContext surfaceFormat{{ir::HostValueKind::format}, {}, {}};
    surfaceFormat.materialize = [](const auto &env, const auto &) {
      return std::make_unique<SurfaceFormatContext>(env.engine());
    };
    registry.setHost("surface.format", surfaceFormat);
    registry.setCommand("editor.validation.failure", {},
                        [](const auto &, auto) -> graph::MatNode {
                          return [](auto &, const auto &) {
                            throw editorError(
                                "editor validation callback failure");
                          };
                        });
    choices.emplace("surface.format", graph::hostContract(surfaceFormat));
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
    for (const auto &[name, record] : workloads) {
      registry.set(name, record.contract, record.factory);
      choices.emplace(name, record.contract);
    }
    prepare();
    if (!candidate)
      throw editorError(diagnostics);
  }
  void injectGui(mlir::ModuleOp module, bool allowInjectedFailure = true) {
    auto entry = module.lookupSymbol<mlir::func::FuncOp>(draft.entryName());
    auto returned = mlir::cast<mlir::func::ReturnOp>(
        entry.getBody().front().getTerminator());
    std::optional<unsigned> presented;
    for (auto &operand : returned->getOpOperands())
      if (ir::isPresentedOperand(operand))
        presented = operand.getOperandNumber();
    unsigned previewIndex = presented.value_or(0);
    for (unsigned i = 0; i < entry.getNumResults(); ++i)
      if (auto name = entry.getResultAttrOfType<mlir::StringAttr>(
              i, "imvk.export_name");
          name && name.getValue() == previewOutput)
        previewIndex = i;
    mlir::Value preview = returned.getNumOperands()
                              ? returned.getOperand(previewIndex)
                              : mlir::Value{};
    auto &scene = preview ? guiPreview : guiEmpty;
    auto external = declaration(
        module, preview ? "scene.graph_gui" : "scene.graph_gui_empty",
        graph::sceneContract(scene));
    auto formatSource = declaration(
        module, "surface.format",
        {ir::WorkloadKind::host, {ir::HostValueKind::format}, {}, {}});
    mlir::OpBuilder builder(module.getContext());
    builder.setInsertionPoint(returned);
    auto location = returned.getLoc();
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
    if (injectFailure && allowInjectedFailure) {
      auto failure = declaration(module, "editor.validation.failure", {});
      call(builder, location, failure, {});
    }
    llvm::SmallVector<mlir::Value> operands{compatible};
    if (preview)
      operands.push_back(preview);
    auto result = call(builder, location, external, operands)->getResult(0);
    auto shown = builder.create<ir::AssumeCompatibleFormatOp>(
        location, result.getType(), result);
    if (presented)
      returned->setOperand(*presented, shown);
    else {
      // Preserve named preview/readback results and append the editor display.
      auto index = entry.getNumResults();
      std::string name = "editor.display";
      for (unsigned suffix = 0;
           llvm::any_of(llvm::seq(0u, index), [&](unsigned i) {
             return entry
                        .getResultAttrOfType<mlir::StringAttr>(
                            i, "imvk.export_name")
                        .getValue() == name;
           });)
        name = "editor.display." + std::to_string(++suffix);
      auto attrs = builder.getDictionaryAttr(
          {builder.getNamedAttr("imvk.export_name",
                                builder.getStringAttr(name)),
           builder.getNamedAttr("imvk.presented", builder.getUnitAttr())});
      if (mlir::failed(entry.insertResult(index, shown.getType(), attrs)))
        throw editorError("could not append the editor display result");
      returned->insertOperands(returned.getNumOperands(), shown.getResult());
    }
  }
  void prepareRecovery() {
    // Keep diagnostics editable even if a dynamic resource/callback fails
    // before the active graph reaches its GUI pass.
    auto usage = environment.engine().swapchainUsage();
    ir::GraphBuilder empty(*draft.context(), draft.entryName());
    injectGui(empty.module(), false);
    recovery = graph::materializeGraph(environment, empty.module(), registry);
    recoveryUsage = usage | environment.engine().swapchainUsage();
    environment.engine().setSwapchainUsage(recoveryUsage);
  }
  void prepare() {
    requested = false;
    diagnostics.clear();
    debugUI.beginAttempt(graph::debug::source(draft));
    savedUsage = environment.engine().swapchainUsage();
    std::string phase = "Draft validation";
    mlir::ScopedDiagnosticHandler handler(
        draft.context(), [&](mlir::Diagnostic &diagnostic) {
          llvm::raw_string_ostream stream(diagnostics);
          diagnostic.print(stream);
          stream << '\n';
          debugUI.addDiagnostic(graphDiagnostic(diagnostic, phase));
          for (auto &note : diagnostic.getNotes())
            debugUI.addDiagnostic(graphDiagnostic(note, phase));
          return mlir::success();
        });
    try {
      auto source = draft.commit([&](mlir::ModuleOp module) {
        debugUI.setSource(graph::debug::source(module));
      });
      if (mlir::failed(source)) {
        debugUI.status =
            "Draft validation failed; previous graph remains active.";
        showOriginal = activeOriginal;
        return;
      }
      pendingSource = text(**source);
      debugUI.setSource(graph::debug::source(**source));
      if (!showOriginal)
        injectGui(**source);
      phase = "Compilation";
      auto start = std::chrono::steady_clock::now();
      auto compiled =
          graph::compile(**source, {.entry = draft.entryName().str()});
      debugUI.compilationMilliseconds =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - start)
              .count();
      if (mlir::failed(compiled)) {
        debugUI.status = "Compilation failed; previous graph remains active.";
        environment.engine().setSwapchainUsage(savedUsage);
        showOriginal = activeOriginal;
        return;
      }
      debugUI.setCompilation(
          graph::debug::inspect(compiled->module(), draft.entryName()));
      phase = "Materialization";
      start = std::chrono::steady_clock::now();
      auto next =
          graph::materializeGraph(environment, std::move(*compiled), registry);
      debugUI.materializationMilliseconds =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - start)
              .count();
      next->setProfilingEnabled(debugUI.profiling);
      pendingFinal = text(next->compiledModule().module());
      candidate = std::move(next);
      candidateOriginal = showOriginal;
      candidateRevision = revision;
      injectFailure = false;
      debugUI.status =
          "Compiled and materialized; awaiting first successful recording.";
    } catch (const graph::RuntimeError &error) {
      diagnostics += error.what();
      GraphDiagnostic diagnostic{phase, error.what(), ""};
      diagnostic.source = error.sourceNode();
      diagnostic.operation = error.operation();
      debugUI.addDiagnostic(std::move(diagnostic));
      debugUI.status = phase + " failed; previous graph remains active.";
      environment.engine().setSwapchainUsage(savedUsage);
      showOriginal = activeOriginal;
    }
  }
  void record(auto &&recordRuntime, const Frame &frame) {
    bool key =
        glfwGetKey(environment.window().rawHandle(), GLFW_KEY_F1) == GLFW_PRESS;
    if (key && !switchKeyDown) {
      switchView();
    }
    switchKeyDown = key;
    if (candidate) {
      try {
        candidate->setProfilingEnabled(debugUI.profiling);
        recordRuntime(*candidate);
      } catch (const graph::RuntimeError &error) {
        const bool committed = candidate->statistics().acceptedBatchCount != 0;
        debugUI.recordRuntime(candidate->statistics());
        GraphDiagnostic diagnostic{"First recording", error.what(), ""};
        diagnostic.source = error.sourceNode();
        diagnostic.operation = error.operation();
        debugUI.addDiagnostic(std::move(diagnostic));
        debugUI.status =
            committed
                ? "Candidate failed after submission; previous graph resumes "
                  "next frame."
                : "Candidate recording failed; previous graph remains active.";
        candidate.reset();
        environment.engine().setSwapchainUsage(activeFailed ? recoveryUsage
                                                            : activeUsage);
        diagnostics = error.what();
        ++validationFailures;
        showOriginal = activeOriginal;
        if (!active)
          throw;
        throw RecordingCancelled(diagnostics);
      }
      active = std::move(candidate);
      activeFailed = false;
      recovery.reset();
      activeOriginal = candidateOriginal;
      activeUsage = environment.engine().swapchainUsage();
      sourceText = std::move(pendingSource);
      finalText = std::move(pendingFinal);
      dirty = revision != candidateRevision;
      ++validationPromotions;
      debugUI.recordRuntime(active->statistics());
      debugUI.status = dirty ? "Latest Apply is active; draft has newer edits."
                             : "Latest Apply is active.";
    } else if (activeFailed) {
      recordRuntime(*recovery);
      ++validationRecoveryFrames;
    } else {
      active->setProfilingEnabled(debugUI.profiling);
      try {
        recordRuntime(*active);
        debugUI.recordRuntime(active->statistics());
      } catch (const graph::RuntimeError &error) {
        debugUI.recordRuntime(active->statistics());
        GraphDiagnostic diagnostic{"Recording", error.what(), ""};
        diagnostic.source = error.sourceNode();
        diagnostic.operation = error.operation();
        debugUI.addDiagnostic(std::move(diagnostic));
        diagnostics = error.what();
        debugUI.status =
            "Active graph recording failed; editor recovery view is active.";
        if (!recovery)
          prepareRecovery();
        activeFailed = true;
        throw RecordingCancelled(diagnostics);
      }
    }
    // The F1 view has input but no drawn GUI to publish a cursor shape.
    if (activeOriginal && !activeFailed)
      glfwSetCursor(environment.window().rawHandle(), nullptr);
    // Swapchain usage is applied on the next acquire, after this frame records.
    if (selectedFile)
      processFile();
    if (requested)
      prepare();
  }
  void processFile() {
    auto path = std::exchange(selectedFile, std::nullopt).value();
    std::string messages;
    mlir::ScopedDiagnosticHandler handler(
        draft.context(), [&](mlir::Diagnostic &diagnostic) {
          llvm::raw_string_ostream stream(messages);
          diagnostic.print(stream);
          stream << '\n';
          return mlir::success();
        });
    try {
      if (fileDialog.mode() == GraphFileDialog::Mode::importIR) {
        // Validate fully before replacing the editable document. The previous
        // runtime remains available if compilation/materialization fails.
        auto imported =
            importGraphSource(path, *draft.context(), draft.entryName());
        auto nextEditor = makeEditor();
        auto nextUI = std::make_unique<GraphEditorUI>(draft, choices);
        draft = std::move(imported);
        editor = std::move(nextEditor);
        ui = std::move(nextUI);
        debugUI.clearSelection();
        changed();
        requested = true;
      } else
        exportGraphSource(path, draft);
      sourceFile = std::move(path);
    } catch (const GraphSourceError &error) {
      fileError = std::string(error.what()) + "\n" + messages;
    }
  }
  void onGui(GraphScene &scene) {
    if (beginGraphEditorHost()) {
      if (ImGui::BeginMenuBar()) {
        if (ImGui::BeginMenu("File")) {
          if (ImGui::MenuItem("Import IR..."))
            fileDialog.open(GraphFileDialog::Mode::importIR, sourceFile);
          if (ImGui::MenuItem("Export IR..."))
            fileDialog.open(GraphFileDialog::Mode::exportIR, sourceFile);
          ImGui::EndMenu();
        }
        if (!sourceFile.empty()) {
          auto name = sourceFile.filename().u8string();
          ImGui::TextDisabled("%s%s",
                              reinterpret_cast<const char *>(name.c_str()),
                              dirty ? " *" : "");
        }
        ImGui::EndMenuBar();
      }
      auto toolbar = [&] {
        ImGui::Text("fps %.2f | %zu operations",
                    environment.window().clock().fps(), draft.nodes().size());
        ImGui::SameLine();
        if (ImGui::Button(dirty ? "Apply changes" : "Recompile"))
          requested = true;
        if (ImGui::IsItemHovered())
          ImGui::SetTooltip("F1: switch between editor and original scene");
        ImGui::SameLine();
        if (ImGui::Button("Experiments"))
          ImGui::OpenPopup("Workshop experiments");
        if (ImGui::BeginPopup("Workshop experiments")) {
          ImGui::TextUnformatted(
              "1. Change compute.shuffle to invert or posterize.");
          ImGui::TextUnformatted(
              "2. Feed Original into the gallery texture input.");
          ImGui::TextUnformatted(
              "3. Change composite to comparison for a split view.");
          ImGui::TextUnformatted(
              "4. Replace measured exposure with 1000 (1x).");
          ImGui::TextUnformatted("5. Reconnect Half extent to Screen extent.");
          ImGui::TextUnformatted("6. Add a writable effect; retain its input "
                                 "to inspect preservation.");
          ImGui::TextUnformatted("Choose an intermediate in Scene preview. "
                                 "Apply changes to run edits.");
          ImGui::EndPopup();
        }
      };
      auto preview = [&] {
        if (scene.resultBuffer()) {
          GUI::setNoAlpha();
          if (linearPreview)
            GUI::filterLinear();
          auto size = ImGui::GetContentRegionAvail();
          if (size.x > 0 && size.y > 0)
            ImGui::Image(scene.resultBuffer(), size);
          GUI::reset();
        } else
          ImGui::TextDisabled("No exported or presented image");
      };
      auto previewControls = [&] {
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 12);
        if (ImGui::BeginCombo("Preview output", previewOutput.c_str())) {
          for (const auto &node : draft.nodes())
            if (node.terminator)
              for (unsigned i = 0; i < node.inputs.size(); ++i) {
                auto name = draft.outputName(i).str();
                if (ImGui::Selectable(name.c_str(), name == previewOutput)) {
                  previewOutput = name;
                  requested = true;
                }
              }
          ImGui::EndCombo();
        }
        ImGui::SameLine();
        ImGui::Checkbox("Linear filtering", &linearPreview);
      };
      if (debugUI.drawPanels(*ui, editor.get(), preview, toolbar,
                             previewControls)) {
        changed();
      }
      if (auto path = fileDialog.draw())
        selectedFile = std::move(*path);
      if (!fileError.empty()) {
        if (!ImGui::IsPopupOpen("File error"))
          ImGui::OpenPopup("File error");
        if (ImGui::BeginPopupModal("File error", nullptr,
                                   ImGuiWindowFlags_AlwaysAutoResize)) {
          ImGui::TextWrapped("%s", fileError.c_str());
          if (ImGui::Button("OK")) {
            fileError.clear();
            ImGui::CloseCurrentPopup();
          }
          ImGui::EndPopup();
        }
      }
    }
    ImGui::End();
    environment.onGui();
  }
  void switchView() {
    showOriginal = !showOriginal;
    requested = true;
  }
  void validationInput(int action) {
    // Exercise the window's installed event dispatch, rather than injecting
    // directly into ImGui: an offscreen input backend would drop these.
    auto *window = environment.window().rawHandle();
    auto key = glfwSetKeyCallback(window, nullptr);
    glfwSetKeyCallback(window, key);
    auto button = glfwSetMouseButtonCallback(window, nullptr);
    glfwSetMouseButtonCallback(window, button);
    if (!key || !button)
      throw editorError("editor input callbacks are missing");
    key(window, GLFW_KEY_F8, 0, action, 0);
    button(window, GLFW_MOUSE_BUTTON_5, action, 0);
  }
  void validationEdit(unsigned step) {
    if (step == 0) {
      for (const auto &node : draft.nodes())
        // Removing a variadic Return input is valid. Break a required operand
        // to exercise a failed Apply while keeping the previous graph alive.
        if (!node.variadicInputType() && !node.inputs.empty() &&
            node.inputs[0]) {
          validationDisconnected = std::pair{node.id, *node.inputs[0]};
          draft.disconnect(node.id, 0);
          requested = true;
          changed();
          return;
        }
      throw editorError(
          "editor acceptance requires a connected fixed-arity input");
    }
    if (step == 1) {
      if (diagnostics.empty() || !active)
        throw editorError(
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
        throw editorError(
            "failed candidate recording did not preserve the active runtime");
      showOriginal = true;
      requested = true;
    } else if (step == 4) {
      showOriginal = false;
      requested = true;
    } else if (step == 5) {
      if (!validationSceneContract)
        throw editorError("editor acceptance requires an available scene");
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
          throw editorError("editor acceptance scene declaration failed");
        validationScene = std::pair{node.id, original};
        draft.find(node.id)->attributes.set(
            "callee", mlir::FlatSymbolRefAttr::get(draft.context(),
                                                   "editor.validation.scene"));
        changed();
        requested = true;
        return;
      }
      throw editorError("editor acceptance could not find a compatible scene");
    } else if (step == 6) {
      if (!validationScene || validationPromotions < 5 ||
          finalText.find("@editor.validation.scene") == std::string::npos)
        throw editorError(
            "compatible scene selection did not reach the active plan");
      draft.find(validationScene->first)
          ->attributes.set("callee", validationScene->second);
      changed();
      requested = true;
    } else if (step == 7 && (validationPromotions < 6 ||
                             validationFailures != 1 || !diagnostics.empty())) {
      throw editorError("editor acceptance did not promote all valid plans");
    } else if (step == 7) {
      const auto &color = active->image("color")->info();
      const auto &texture = active->image("texture")->info();
      const auto &bloom = active->image("bloom")->info();
      const auto &surface =
          environment.engine().swapchain().get().images().front().fullInfo();
      if (color.format != surface.format ||
          color.extent.width != surface.extent.width ||
          color.extent.height != surface.extent.height ||
          texture.format != VK_FORMAT_R8G8B8A8_UNORM ||
          bloom.format != VK_FORMAT_R32G32B32A32_SFLOAT ||
          bloom.extent.width != surface.extent.width ||
          bloom.extent.height != surface.extent.height)
        throw editorError(
            "named default graph outputs do not match their runtime metadata");
      prepareRecovery();
      activeFailed = true;
      requested = true;
    } else if (step == 8 && (validationRecoveryFrames != 1 || activeFailed ||
                             candidate || validationPromotions < 7)) {
      throw editorError(
          "editor recovery view did not reapply the source graph");
    } else if (step == 8) {
      ir::GraphBuilder prototype(*draft.context());
      auto image =
          prototype.makeImage(prototype.extent({16, 16, 1}),
                              prototype.format(VK_FORMAT_R8G8B8A8_UNORM));
      auto snapshot =
          draft.append(*prototype.readbackImage(image).getDefiningOp());
      for (const auto &node : draft.nodes())
        if (node.terminator && !node.inputs.empty() && node.inputs.front()) {
          if (!draft.connect(snapshot, 0, *node.inputs.front()))
            throw editorError(
                "editor readback acceptance could not connect its source");
          changed();
          requested = true;
          return;
        }
      throw editorError(
          "editor readback acceptance requires an exported image");
    } else if (step == 9) {
      if (candidate || validationPromotions < 8 ||
          finalText.find("imvk.readback_image") == std::string::npos ||
          !active->statistics().acceptedBatchCount)
        throw editorError("editor readback did not reach the active plan");
      validationInput(GLFW_PRESS);
    } else if (step == 10) {
      bool received = ImGui::IsKeyDown(ImGuiKey_F8) &&
                      ImGui::GetIO().MouseDown[GLFW_MOUSE_BUTTON_5];
      validationInput(GLFW_RELEASE);
      if (!received)
        throw editorError(
            "editor window input was lost after readback recompilation");
      switchView();
    } else if (step == 11) {
      if (!activeOriginal || candidate)
        throw editorError("F1 acceptance did not activate the original scene");
      validationInput(GLFW_PRESS);
    } else if (step == 12) {
      bool received = ImGui::IsKeyDown(ImGuiKey_F8) &&
                      ImGui::GetIO().MouseDown[GLFW_MOUSE_BUTTON_5];
      validationInput(GLFW_RELEASE);
      if (!received)
        throw editorError("original scene window input was lost after readback "
                          "recompilation");
      switchView();
    } else if (step == 13) {
      if (activeOriginal || candidate)
        throw editorError("F1 acceptance did not return to the editor");
      validationInput(GLFW_PRESS);
    } else if (step == 14) {
      bool received = ImGui::IsKeyDown(ImGuiKey_F8) &&
                      ImGui::GetIO().MouseDown[GLFW_MOUSE_BUTTON_5];
      validationInput(GLFW_RELEASE);
      if (!received)
        throw editorError(
            "editor input was lost after returning from the original scene");
    }
  }
};

GraphEditor::GraphEditor(
    const RuntimeEnvironment &env, mlir::OwningOpRef<mlir::ModuleOp> initial,
    SceneTable scenes, ComputeContextTable computes,
    std::map<std::string, graph::WorkloadRegistry::Record> workloads)
    : m_impl(
          std::make_unique<Impl>(env, *initial, scenes, computes, workloads)) {}
GraphEditor::~GraphEditor() = default;
void GraphEditor::onRecord(vkw::BufferRecorder &commands, const Frame &frame) {
  m_impl->record([&](graph::Runtime &runtime) { runtime.run(commands, frame); },
                 frame);
}
vkw::SubmitInfo GraphEditor::execute(const Frame &frame) {
  vkw::SubmitInfo tail;
  m_impl->record(
      [&](graph::Runtime &runtime) { tail = runtime.execute(frame); }, frame);
  return tail;
}
void GraphEditor::requestValidationEdit(unsigned step) {
  m_impl->validationEdit(step);
}
} // namespace imvk::utils

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
