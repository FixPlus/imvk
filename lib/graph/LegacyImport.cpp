#include "imvk/graph/LegacyImport.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include <mlir/IR/Verifier.h>
#include <stdexcept>

namespace imvk::graph {
mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>>
importWorkflow(const Workflow &workflow, mlir::MLIRContext &context,
               const LegacyImportOptions &options) {
  ir::GraphBuilder builder(context, options.entry);
  std::unordered_map<const Value *, ImportedValue> values;
  auto fail = [&](const Node *node, llvm::Twine message) {
    auto diagnostic = mlir::emitError(builder.location(), "legacy import: ");
    diagnostic << message;
    if (node)
      diagnostic << " (node '" << node->name() << "')";
    return mlir::failure();
  };
  auto call = [&](llvm::StringRef name, const ir::WorkloadContract &contract,
                  mlir::ValueRange operands)
      -> mlir::FailureOr<llvm::SmallVector<ImportedValue>> {
    auto declaration = builder.declareWorkload(name, contract);
    if (mlir::failed(declaration))
      return mlir::failure();
    auto results = builder.call(*declaration, operands);
    if (mlir::failed(results))
      return mlir::failure();
    llvm::SmallVector<ImportedValue> imported;
    for (auto value : *results)
      imported.emplace_back(value);
    return imported;
  };
  try {
    for (const Node &node : workflow) {
      for (const auto &result : node.results())
        if (!result.typeOrNull())
          return fail(&node, "result has no legacy type");
        else if (!isa<ImageTy>(result.typeOrNull()) &&
                 !isa<FormatTy>(result.typeOrNull()) &&
                 !isa<IntegerScalarTy>(result.typeOrNull()) &&
                 !isa<ExtentsTy>(result.typeOrNull()))
          return fail(&node, "unsupported legacy resource type");
      llvm::SmallVector<ImportedValue> operands;
      for (const auto &use : node.uses()) {
        if (!use.hasValue() || !values.contains(&use.value()))
          return fail(&node,
                      "operand is missing or is not defined before its user");
        operands.push_back(values.at(&use.value()));
      }
      auto scalar = [&](size_t i) {
        return std::get<mlir::Value>(operands[i]);
      };
      auto extent = [&](size_t i) {
        return std::get<ir::ExtentValue>(operands[i]);
      };
      auto resizedExtent = [&](size_t i,
                               std::optional<VkImageType> overrideKind) {
        auto result = extent(i);
        if (overrideKind) {
          switch (*overrideKind) {
          case VK_IMAGE_TYPE_1D:
            result.kind = builder.kind(ir::ImageKind::oneD);
            break;
          case VK_IMAGE_TYPE_2D:
            result.kind = builder.kind(ir::ImageKind::twoD);
            break;
          case VK_IMAGE_TYPE_3D:
            result.kind = builder.kind(ir::ImageKind::threeD);
            break;
          default:
            throw std::invalid_argument("unsupported image kind override");
          }
        }
        return result;
      };
      llvm::SmallVector<ImportedValue> results;
      if (auto *constant = dyn_cast<const Constant<IntegerScalarTy>>(&node))
        results.emplace_back(builder.integer(constant->value));
      else if (auto *constant = dyn_cast<const Constant<FormatTy>>(&node))
        results.emplace_back(builder.format(constant->value));
      else if (auto *constant = dyn_cast<const Constant<ExtentsTy>>(&node)) {
        auto value = constant->value;
        results.emplace_back(
            builder.extent({value.width, value.height, value.depth}));
      } else if (isa<ScreenExtents>(&node))
        results.emplace_back(builder.screenExtent());
      else if (isa<HalfExtents>(&node))
        results.emplace_back(builder.halfExtent(extent(0)));
      else if (isa<GetExtents>(&node))
        results.emplace_back(builder.imageExtent(scalar(0)));
      else if (isa<MakeImage>(&node))
        results.emplace_back(
            builder.makeImage(extent(0), scalar(1), scalar(2), scalar(3)));
      else if (auto *resize = dyn_cast<const ResizeImage>(&node))
        results.emplace_back(builder.resizeImage(
            scalar(0), resizedExtent(1, resize->getImageType())));
      else if (auto *resize = dyn_cast<const ConvertResizeImage>(&node))
        results.emplace_back(builder.convertResizeImage(
            scalar(0), resizedExtent(1, resize->getImageType()), scalar(2)));
      else if (isa<ConvertFormat>(&node))
        results.emplace_back(builder.convertFormat(scalar(0), scalar(1)));
      else if (isa<Clone<ImageTy>>(&node))
        results.emplace_back(builder.cloneImage(scalar(0)));
      else if (isa<Copy<ImageTy>>(&node))
        results.emplace_back(builder.copyImage(scalar(0), scalar(1)));
      else if (isa<AssumeCompatibleFormat>(&node))
        results.emplace_back(builder.assumeCompatibleFormat(scalar(0)));
      else if (isa<AssumeCompatibleExtents>(&node))
        results.emplace_back(builder.assumeCompatibleExtents(scalar(0)));
      else if (isa<Barrier<ImageTy>>(&node)) {
        auto *use = dyn_cast<const ImageUseInfo>(node.uses()[0].info());
        auto *definition =
            dyn_cast<const ImageDefInfo>(&node.results()[0].info());
        results.emplace_back(builder.barrier(scalar(0), use->access.layout,
                                             definition->access.layout));
      } else if (isa<Present>(&node))
        builder.present(scalar(0));
      else if (isa<Dynamic<IntegerScalarTy>>(&node) ||
               isa<Dynamic<FormatTy>>(&node)) {
        auto found = options.hostSources.find(&node);
        if (found == options.hostSources.end())
          return fail(&node,
                      "dynamic source requires an explicit workload name");
        ir::WorkloadContract contract;
        contract.kind = ir::WorkloadKind::host;
        contract.hostResult = isa<Dynamic<FormatTy>>(&node)
                                  ? ir::HostResultKind::format
                                  : ir::HostResultKind::integer;
        auto imported = call(found->second, contract, {});
        if (mlir::failed(imported))
          return mlir::failure();
        results = std::move(*imported);
      } else if (isa<RenderPass>(&node) || isa<ComputePass>(&node)) {
        std::string name;
        ir::WorkloadContract contract;
        if (auto *render = dyn_cast<const RenderPass>(&node)) {
          auto found = options.scenes.find(&render->scene());
          if (found == options.scenes.end())
            return fail(&node, "scene requires an explicit workload name");
          name = found->second;
          contract = sceneContract(render->scene());
        } else {
          const auto &compute =
              static_cast<const ComputePass &>(node).computeContext();
          auto found = options.compute.find(&compute);
          if (found == options.compute.end())
            return fail(&node,
                        "compute context requires an explicit workload name");
          name = found->second;
          contract = computeContract(compute);
        }
        llvm::SmallVector<mlir::Value> images;
        for (size_t i = 0; i != operands.size(); ++i)
          images.push_back(scalar(i));
        auto imported = call(name, contract, images);
        if (mlir::failed(imported))
          return mlir::failure();
        results = std::move(*imported);
      } else {
        auto found = options.adapters.find(&node);
        if (found == options.adapters.end())
          return fail(&node, "unsupported custom node; provide an import "
                             "adapter emitting a command workload");
        auto imported = found->second(node, builder, operands);
        if (mlir::failed(imported))
          return mlir::failure();
        results = std::move(*imported);
      }
      if (results.size() != node.results().size())
        return fail(&node,
                    "adapter result count does not match the legacy node");
      for (size_t i = 0; i != results.size(); ++i) {
        const auto &legacyType = node.results()[i].type();
        if (isa<ExtentsTy>(&legacyType)) {
          if (!std::holds_alternative<ir::ExtentValue>(results[i]))
            return fail(&node,
                        "expected an extent result with kind provenance");
        } else {
          auto *value = std::get_if<mlir::Value>(&results[i]);
          if (!value || !*value ||
              (isa<ImageTy>(&legacyType) &&
               !llvm::isa<ir::ImageType>(value->getType())) ||
              (isa<FormatTy>(&legacyType) &&
               !llvm::isa<ir::FormatType>(value->getType())) ||
              (isa<IntegerScalarTy>(&legacyType) &&
               !value->getType().isInteger(64)))
            return fail(&node, "adapter returned an incompatible result type");
        }
        values.emplace(&node.results()[i], results[i]);
      }
    }
    llvm::SmallVector<ir::NamedOutput> outputs;
    for (const auto &[name, value] : options.outputs) {
      auto found = values.find(value);
      if (found == values.end() ||
          !std::holds_alternative<mlir::Value>(found->second))
        return fail(nullptr, "export references a missing or non-image value");
      outputs.push_back({name, std::get<mlir::Value>(found->second)});
    }
    if (mlir::failed(builder.setOutputs(outputs)) ||
        mlir::failed(mlir::verify(builder.module())))
      return mlir::failure();
    return builder.takeModule();
  } catch (const std::exception &error) {
    return fail(nullptr, error.what());
  }
}
} // namespace imvk::graph

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
