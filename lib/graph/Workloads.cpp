#include "imvk/graph/Workloads.hpp"
#include "imvk/graph/IR/ImvkOps.hpp"
#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"
#include <mlir/IR/SymbolTable.h>
#include <mlir/IR/Verifier.h>
#include <stdexcept>
namespace imvk::graph {
namespace {
WorkloadRegistry::Factory
cloneFactory(const WorkloadRegistry::Factory &factory) {
  return std::visit(
      [](const auto &callback) -> WorkloadRegistry::Factory {
        // Copy user code before entering variant construction. The pinned GCC
        // 16 toolchain crashes unwinding a throwing variant copy.
        auto owned = callback;
        return WorkloadRegistry::Factory{std::in_place_type<decltype(owned)>,
                                         std::move(owned)};
      },
      factory);
}
} // namespace
WorkloadRegistry::Record::Record(const Record &other)
    : Record(other.contract, cloneFactory(other.factory)) {}
WorkloadRegistry::Record &
WorkloadRegistry::Record::operator=(const Record &other) {
  if (this != &other) {
    Record candidate(other);
    *this = std::move(candidate);
  }
  return *this;
}
ir::WorkloadContract sceneContract(const Scene &scene) {
  ir::WorkloadContract result{ir::WorkloadKind::render, {}, {}, {}};
  for (const auto &binding : scene.attachments) {
    if (ir::bindingWrites(binding))
      result.resultBindings.push_back(
          static_cast<int32_t>(result.bindings.size()));
    result.bindings.emplace_back(binding);
  }
  for (const auto &binding : scene.descriptors)
    result.bindings.emplace_back(binding);
  return result;
}
ir::WorkloadContract computeContract(const ComputeContext &context) {
  ir::WorkloadContract result{ir::WorkloadKind::compute, {}, {}, {}};
  for (const auto &binding : context.descriptors) {
    if (binding.writable)
      result.resultBindings.push_back(
          static_cast<int32_t>(result.bindings.size()));
    result.bindings.emplace_back(binding);
  }
  return result;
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
  m_records.insert_or_assign(name.str(),
                             Record{std::move(contract), std::move(factory)});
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
mlir::FailureOr<WorkloadRegistry::Record>
WorkloadRegistry::resolve(mlir::Operation &call) const {
  auto symbol = call.getAttrOfType<mlir::FlatSymbolRefAttr>("callee");
  if (!symbol) {
    call.emitOpError("requires a flat symbol reference 'callee'");
    return mlir::failure();
  }
  auto declaration =
      mlir::SymbolTable::lookupNearestSymbolFrom<ir::ExternOp>(&call, symbol);
  if (!declaration) {
    call.emitOpError("missing workload declaration ") << symbol;
    return mlir::failure();
  }
  auto contract = ir::readContract(declaration);
  if (mlir::failed(contract))
    return mlir::failure();
  auto found = m_records.find(symbol.getValue().str());
  if (found == m_records.end() || found->second.contract != *contract) {
    auto diagnostic =
        call.emitOpError(found == m_records.end()
                             ? "missing registered workload "
                             : "registered workload contract mismatch for ");
    diagnostic << "@" << declaration.getSymName();
    diagnostic.attachNote(declaration.getLoc()) << "workload declared here";
    return mlir::failure();
  }
  return found->second;
}

} // namespace imvk::graph

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
