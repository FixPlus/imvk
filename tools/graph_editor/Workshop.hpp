#pragma once
#include "IMVKGraphEditor.hpp"
#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/WorkloadRegistry.hpp"

namespace imvk::utils {
using EditorWorkloads = std::map<std::string, graph::WorkloadRegistry::Record>;
EditorWorkloads workshopWorkloads();
mlir::Value workshopBloom(ir::GraphBuilder &graph, mlir::Value hdrInput,
                          const EditorWorkloads &workloads);
mlir::OwningOpRef<mlir::ModuleOp>
workshopModule(mlir::MLIRContext &context, const graph::Scene &scene,
               const graph::Scene &offscreen, const graph::Scene &shadow,
               const EditorWorkloads &workloads);
} // namespace imvk::utils
