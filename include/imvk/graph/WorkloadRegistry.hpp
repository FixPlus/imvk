#pragma once
#include "imvk/graph/Workloads.hpp"
#include <functional>
#include <span>
#include <string>
#include <unordered_map>
#include <variant>

namespace imvk::graph {
// Factories run once during materialization. Copy required handles into the
// returned workload; argument spans/descriptions and factory captures are not
// retained by the runtime. FONodes handle subsequent resource reconstruction.
class WorkloadRegistry {
public:
  using HostInteger = std::function<uint64_t()>;
  using HostFormat = std::function<uint32_t()>;
  using HostFactory = decltype(HostContext::materialize);
  using RenderFactory = decltype(Scene::materialize);
  using ComputeFactory = decltype(ComputeContext::materialize);
  using CommandFactory = std::function<MatNode(const RuntimeEnvironment &,
                                               std::span<const MatImage>)>;
  struct CommandRuntimeInfo {
    std::span<const MatImage> images;
    std::span<const MatHostInput> parameters;
  };
  using ParameterizedCommandFactory = std::function<MatNode(
      const RuntimeEnvironment &, const CommandRuntimeInfo &)>;
  using Factory = std::variant<HostFactory, RenderFactory, ComputeFactory,
                               CommandFactory, ParameterizedCommandFactory>;
  struct Record {
    ir::WorkloadContract contract;
    Factory factory;
    Record() = default;
    Record(ir::WorkloadContract contract, Factory factory)
        : contract(std::move(contract)), factory(std::move(factory)) {}
    Record(const Record &other);
    Record &operator=(const Record &other);
    Record(Record &&) noexcept = default;
    Record &operator=(Record &&) noexcept = default;
  };
  void set(llvm::StringRef name, ir::WorkloadContract contract,
           Factory factory);
  void setHost(llvm::StringRef name, const HostContext &context) {
    setHost(name, hostContract(context), context.materialize);
  }
  void setHost(llvm::StringRef name, ir::WorkloadContract contract,
               HostFactory factory);
  // Convenience adapters; callbacks are copied into each materialized object.
  void setHostInteger(llvm::StringRef name, HostInteger callback);
  void setHostFormat(llvm::StringRef name, HostFormat callback);
  void setScene(llvm::StringRef name, const Scene &scene);
  void setCompute(llvm::StringRef name, const ComputeContext &context);
  void setRender(llvm::StringRef name, ir::WorkloadContract contract,
                 RenderFactory factory);
  void setCompute(llvm::StringRef name, ir::WorkloadContract contract,
                  ComputeFactory factory);
  void setCommand(llvm::StringRef name, ir::WorkloadContract contract,
                  CommandFactory factory);

  void setParameterizedCommand(llvm::StringRef name,
                               ir::WorkloadContract contract,
                               ParameterizedCommandFactory factory);

  // Resolves the call's declaration and checks the registered contract.
  // Returns an owned copy, independent of later registry replacement.
  // Borrowed callback captures keep their ordinary caller lifetime.
  mlir::FailureOr<Record> resolve(mlir::Operation &call) const;

private:
  std::unordered_map<std::string, Record> m_records;
};

} // namespace imvk::graph
