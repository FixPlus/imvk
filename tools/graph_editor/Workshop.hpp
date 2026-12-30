#pragma once
#include "IMVKGraphEditor.hpp"
#include "imvk/graph/WorkloadRegistry.hpp"

namespace imvk::utils {
using EditorWorkloads = std::map<std::string, graph::WorkloadRegistry::Record>;
EditorWorkloads workshopWorkloads();
mlir::OwningOpRef<mlir::ModuleOp>
workshopModule(mlir::MLIRContext &context, const graph::Scene &scene,
               const graph::Scene &offscreen, const EditorWorkloads &workloads);
} // namespace imvk::utils
