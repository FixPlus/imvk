#include "imvk/graph/Workloads.hpp"
#include "imvk/graph/IR/ImvkOps.hpp"
#include <limits>
#include <stdexcept>

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include <mlir/IR/Verifier.h>

namespace imvk::graph {
namespace {
ir::FormatConstraint convertFormat(const FormatConstraintInfo &source) {
  ir::FormatConstraint result;
  for (size_t i = 0; i != source.channels.size(); ++i)
    if (const auto &channel = source.channels[i]) {
      auto &target = result[i];
      target.presence = channel->bitwidth && *channel->bitwidth == 0
                            ? ir::ChannelPresence::absent
                            : ir::ChannelPresence::present;
      if (channel->bitwidth) {
        if (*channel->bitwidth >
            static_cast<unsigned>(std::numeric_limits<int32_t>::max()))
          throw std::invalid_argument("legacy format bit-width constraint "
                                      "exceeds the supported representation");
        target.bits = static_cast<int32_t>(*channel->bitwidth);
      }
      if (channel->numericFormat)
        target.numeric = static_cast<ir::NumericFormat>(
            static_cast<unsigned>(*channel->numericFormat) + 1);
    }
  return result;
}
ir::ViewType convertView(const ImageUseInfo &source) {
  if (!source.viewTypeConstraint)
    return ir::ViewType::any;
  auto view =
      ir::symbolizeViewType(static_cast<uint32_t>(*source.viewTypeConstraint));
  if (!view || *view == ir::ViewType::any)
    throw std::invalid_argument("unsupported legacy image view constraint "
                                "(cube views are unsupported)");
  return *view;
}
ir::ImageAccess convertAccess(ImageAccessInfo source) {
  return {source.stageFlags, source.accessFlags, source.usage,
          static_cast<uint32_t>(source.layout)};
}
ir::DescriptorContract convertDescriptor(const DescriptorUseInfo &descriptor,
                                         bool compute) {
  auto *original =
      dyn_cast<const ImageDescriptorUseInfo>(&descriptor.useInfo());
  if (!original)
    throw std::invalid_argument(
        "only image workload descriptors are supported");
  auto info = *original;
  if (compute)
    info.setShaderStages(VK_SHADER_STAGE_COMPUTE_BIT);
  ir::DescriptorContract result;
  switch (info.type()) {
  case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
    result.kind = ir::DescriptorKind::sampledImage;
    break;
  case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
    result.kind = ir::DescriptorKind::combinedSampler;
    break;
  case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
    result.kind = ir::DescriptorKind::storageImage;
    break;
  default:
    throw std::invalid_argument("unsupported workload descriptor type");
  }
  result.stages = info.shaderStages();
  result.writable = descriptor.isPassthrough();
  if (result.writable &&
      (!compute || result.kind != ir::DescriptorKind::storageImage))
    throw std::invalid_argument(
        "legacy passthrough descriptors require compute storage images");
  if (result.writable)
    info.access.accessFlags |= VK_ACCESS_SHADER_WRITE_BIT;
  result.format = convertFormat(info.formatConstraint);
  result.view = convertView(info);
  result.use = convertAccess(info.access);
  if (result.writable) {
    result.definition = result.use;
    result.definition.access = VK_ACCESS_SHADER_WRITE_BIT;
    result.definition.stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  }
  return result;
}
} // namespace

ir::WorkloadContract sceneContract(const Scene &scene) {
  ir::WorkloadContract contract;
  contract.kind = ir::WorkloadKind::render;
  for (const auto &info : scene.attachments) {
    ir::AttachmentContract binding;
    binding.role = static_cast<ir::AttachmentRole>(info.kind);
    binding.load = static_cast<ir::LoadOp>(info.load);
    binding.store = info.kind == ImageAttachmentUseInfo::Kind::color
                        ? ir::StoreOp::store
                        : ir::StoreOp::dontCare;
    if (info.kind == ImageAttachmentUseInfo::Kind::depth)
      binding.clear = {1, 0, 0, 0};
    binding.format = convertFormat(info.formatConstraint);
    binding.view = convertView(info);
    binding.use = convertAccess(info.access);
    if (info.kind != ImageAttachmentUseInfo::Kind::input) {
      binding.definition = convertAccess(info.defFromThis().access);
      contract.resultBindings.push_back(
          static_cast<int32_t>(contract.bindings.size()));
    }
    contract.bindings.emplace_back(binding);
  }
  for (const auto &descriptor : scene.descriptors)
    contract.bindings.emplace_back(convertDescriptor(descriptor, false));
  return contract;
}
ir::WorkloadContract computeContract(const ComputeContext &context) {
  ir::WorkloadContract contract;
  contract.kind = ir::WorkloadKind::compute;
  for (const auto &descriptor : context.descriptors) {
    auto binding = convertDescriptor(descriptor, true);
    if (binding.writable)
      contract.resultBindings.push_back(
          static_cast<int32_t>(contract.bindings.size()));
    contract.bindings.emplace_back(binding);
  }
  return contract;
}

void WorkloadRegistry::set(llvm::StringRef name, ir::WorkloadContract contract,
                           Factory factory) {
  if (name.empty())
    throw std::invalid_argument("workload name must not be empty");
  if (auto error = ir::invalidContract(contract))
    throw std::invalid_argument(*error);
  bool matches = std::visit(
      [&](const auto &callback) {
        using T = std::decay_t<decltype(callback)>;
        if (!callback)
          return false;
        if constexpr (std::is_same_v<T, HostInteger>)
          return contract.kind == ir::WorkloadKind::host &&
                 contract.hostResult == ir::HostResultKind::integer;
        else if constexpr (std::is_same_v<T, HostFormat>)
          return contract.kind == ir::WorkloadKind::host &&
                 contract.hostResult == ir::HostResultKind::format;
        else if constexpr (std::is_same_v<T, RenderFactory>)
          return contract.kind == ir::WorkloadKind::render;
        else if constexpr (std::is_same_v<T, ComputeFactory>)
          return contract.kind == ir::WorkloadKind::compute;
        else
          return contract.kind == ir::WorkloadKind::command;
      },
      factory);
  if (!matches)
    throw std::invalid_argument(
        "workload factory is empty or disagrees with its contract kind");
  m_records.insert_or_assign(
      name.str(), std::make_shared<const Record>(
                      Record{std::move(contract), std::move(factory)}));
}
void WorkloadRegistry::setHostInteger(llvm::StringRef name,
                                      HostInteger callback) {
  set(name, {ir::WorkloadKind::host, ir::HostResultKind::integer, {}, {}},
      Factory{std::in_place_type<HostInteger>, std::move(callback)});
}
void WorkloadRegistry::setHostFormat(llvm::StringRef name,
                                     HostFormat callback) {
  set(name, {ir::WorkloadKind::host, ir::HostResultKind::format, {}, {}},
      Factory{std::in_place_type<HostFormat>, std::move(callback)});
}
void WorkloadRegistry::setScene(llvm::StringRef name, const Scene &scene) {
  setRender(name, sceneContract(scene), scene.materialization);
}
void WorkloadRegistry::setCompute(llvm::StringRef name,
                                  const ComputeContext &context) {
  setCompute(name, computeContract(context), context.materialization);
}
void WorkloadRegistry::setRender(llvm::StringRef name,
                                 ir::WorkloadContract contract,
                                 RenderFactory factory) {
  set(name, std::move(contract),
      Factory{std::in_place_type<RenderFactory>, std::move(factory)});
}
void WorkloadRegistry::setCompute(llvm::StringRef name,
                                  ir::WorkloadContract contract,
                                  ComputeFactory factory) {
  set(name, std::move(contract),
      Factory{std::in_place_type<ComputeFactory>, std::move(factory)});
}
void WorkloadRegistry::setCommand(llvm::StringRef name,
                                  ir::WorkloadContract contract,
                                  CommandFactory factory) {
  set(name, std::move(contract),
      Factory{std::in_place_type<CommandFactory>, std::move(factory)});
}

mlir::FailureOr<WorkloadRegistry::Resolved>
WorkloadRegistry::resolve(ir::ExternOp declaration,
                          mlir::Operation *call) const {
  auto contract = ir::readContract(declaration);
  if (mlir::failed(contract))
    return mlir::failure();
  auto found = m_records.find(declaration.getSymName().str());
  if (found == m_records.end() || found->second->contract != *contract) {
    auto diagnostic =
        (call ? call : declaration.getOperation())
            ->emitOpError(found == m_records.end()
                              ? "missing registered workload "
                              : "registered workload contract mismatch for ");
    diagnostic << "@" << declaration.getSymName();
    diagnostic.attachNote(declaration.getLoc()) << "workload declared here";
    return mlir::failure();
  }
  return found->second;
}
mlir::FailureOr<WorkloadRegistry::Snapshot>
WorkloadRegistry::snapshot(mlir::func::FuncOp entry) const {
  Snapshot result;
  if (!entry || entry.isExternal() || !llvm::hasSingleElement(entry.getBody()))
    return mlir::failure();
  if (mlir::failed(mlir::verify(entry)))
    return mlir::failure();
  for (auto &operation : entry.getBody().front()) {
    if (!mlir::isa<ir::HostCallOp, ir::RenderPassOp, ir::ComputePassOp,
                   ir::CommandCallOp>(operation))
      continue;
    auto reference = operation.getAttrOfType<mlir::FlatSymbolRefAttr>("callee");
    auto declaration = mlir::SymbolTable::lookupNearestSymbolFrom<ir::ExternOp>(
        &operation, reference);
    if (!declaration)
      return operation.emitOpError("unresolved workload declaration"),
             mlir::failure();
    auto resolved = resolve(declaration, &operation);
    if (mlir::failed(resolved))
      return mlir::failure();
    result.insert_or_assign(reference.getValue().str(), *resolved);
  }
  return result;
}
} // namespace imvk::graph

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
