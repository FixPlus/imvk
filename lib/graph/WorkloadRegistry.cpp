#include "imvk/graph/WorkloadRegistry.hpp"
#include "imvk/graph/IR/ImvkOps.hpp"
#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"
#include <mlir/IR/SymbolTable.h>
#include <mlir/IR/Verifier.h>
#include <stdexcept>
namespace imvk::graph {
namespace {
template <HostResult T, typename Callback>
class CallbackHostContext final : public MatHostContext<T> {
public:
  explicit CallbackHostContext(Callback callback)
      : m_callback(std::move(callback)) {}
  T onHost(const Frame &) override {
    auto current = m_callback();
    if constexpr (std::same_as<T, VkFormat>)
      // Check representability before converting the legacy integer callback's
      // result to an enum. Supported-format validation belongs to the runtime.
      if (current > static_cast<uint32_t>(VK_FORMAT_MAX_ENUM))
        throw RuntimeError(
            RuntimeError::Code::invalidDynamicValue,
            "host producer returned an unsupported image format");
    return static_cast<T>(current);
  }

private:
  Callback m_callback;
};

template <HostResult T, typename Callback>
HostContext<T> callbackHostContext(Callback callback) {
  if (!callback)
    throw std::invalid_argument("host callback must not be empty");
  return {[callback = std::move(callback)](const RuntimeEnvironment &,
                                           const auto &) {
    return std::make_unique<CallbackHostContext<T, Callback>>(callback);
  }};
}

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
        if constexpr (std::is_same_v<T, HostIntegerFactory>)
          return contract.kind == ir::WorkloadKind::host &&
                 contract.hostResult == ir::HostResultKind::integer;
        else if constexpr (std::is_same_v<T, HostFormatFactory>)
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
  setHost(name, callbackHostContext<uint64_t>(std::move(callback)));
}
void WorkloadRegistry::setHostFormat(llvm::StringRef name,
                                     HostFormat callback) {
  setHost(name, callbackHostContext<VkFormat>(std::move(callback)));
}
void WorkloadRegistry::setHost(llvm::StringRef name,
                               ir::WorkloadContract contract,
                               HostIntegerFactory factory) {
  set(name, std::move(contract),
      Factory{std::in_place_type<HostIntegerFactory>, std::move(factory)});
}
void WorkloadRegistry::setHost(llvm::StringRef name,
                               ir::WorkloadContract contract,
                               HostFormatFactory factory) {
  set(name, std::move(contract),
      Factory{std::in_place_type<HostFormatFactory>, std::move(factory)});
}
void WorkloadRegistry::setScene(llvm::StringRef name, const Scene &scene) {
  setRender(name, sceneContract(scene), scene.materialize);
}
void WorkloadRegistry::setCompute(llvm::StringRef name,
                                  const ComputeContext &context) {
  setCompute(name, computeContract(context), context.materialize);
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
