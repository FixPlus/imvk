#pragma once
#include "imvk/graph/Compilation.hpp"
#include "imvk/graph/RuntimeObjects.hpp"
#include "imvk/graph/Support/Statistics.hpp"
#include <memory>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace imvk::graph {
class RuntimeError : public std::runtime_error {
public:
  enum class Code {
    invalidWorkflow,
    unsupportedExecution,
    missingCallback,
    invalidDynamicValue
  };
  RuntimeError(Code code, std::string message, uint64_t source = 0,
               std::optional<size_t> operation = std::nullopt)
      : std::runtime_error(std::move(message)), m_code(code), m_source(source),
        m_operation(operation) {}
  Code code() const noexcept { return m_code; }
  uint64_t sourceNode() const noexcept { return m_source; }
  std::optional<size_t> operation() const noexcept { return m_operation; }

  // Attach missing provenance without replacing existing context or the
  // message.
  void attachContext(uint64_t source, size_t operation) noexcept {
    if (!m_source)
      m_source = source;
    if (!m_operation)
      m_operation = operation;
  }

private:
  Code m_code;
  uint64_t m_source;
  std::optional<size_t> m_operation;
};

class RuntimeEnvironment {
public:
  RuntimeEnvironment(GraphicsEngine &ge) : m_ge(ge) {}

  GraphicsEngine &engine() const { return m_ge; }

  virtual ~RuntimeEnvironment() = default;

private:
  GraphicsEngine &m_ge;
};

class WorkloadRegistry;

// Owns a frozen compiled module and runtime handles. Keep its MLIR context and
// borrowed environment/callback state alive through use, and flush recorded
// work before releasing borrowed state. Release frame handles before the
// engine.
class Runtime {
public:
  virtual ~Runtime() = default;
  Runtime(const Runtime &) = delete;
  Runtime &operator=(const Runtime &) = delete;
  virtual const CompiledModule &compiledModule() const = 0;
  virtual const MatImage &image(llvm::StringRef name) const = 0;
  virtual const MatImage &image(mlir::Value compiledValue) const = 0;
  virtual MatImageView imageView(llvm::StringRef name) = 0;
  // Recursive recording is rejected. Independent runtimes may record into the
  // same frame; callbacks must not destroy their active runtime.
  virtual void run(vkw::BufferRecorder &recorder, const Frame &frame) = 0;
  // One owning graph execution per frame callback. Return its final tail to
  // the engine; accepted earlier batches remain owned even if execution fails.
  virtual vkw::SubmitInfo execute(const Frame &) {
    throw RuntimeError(RuntimeError::Code::unsupportedExecution,
                       "this runtime does not support owning execution");
  }
  virtual const RuntimeEnvironment &env() const = 0;
  virtual void dumpResourcePlan(std::ostream &os) const = 0;
  virtual void setProfilingEnabled(bool enabled) = 0;
  // Engine-thread inspection between run() calls. The next run replaces this
  // snapshot and invalidates references to it; copy it to retain a frame.
  virtual const RuntimeStatistics &statistics() const = 0;

protected:
  Runtime() = default;
};

// Materialization invokes workload factories once and returns a uniquely owned
// executable runtime. The source module is compiled into an owned frozen clone.
std::unique_ptr<Runtime> materializeGraph(const RuntimeEnvironment &env,
                                          mlir::ModuleOp source,
                                          const WorkloadRegistry &registry,
                                          const CompileOptions &options = {});
std::unique_ptr<Runtime> materializeGraph(const RuntimeEnvironment &env,
                                          CompiledModule &&compiled,
                                          const WorkloadRegistry &registry);
} // namespace imvk::graph
