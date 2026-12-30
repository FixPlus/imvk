#include "Runtime.hpp"
#include "imvk/graph/WorkloadRegistry.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/Support/Debug.hpp"
#include "imvk/graph/Transforms/Metadata.hpp"
#include "imvk/graph/Transforms/Passes.hpp"
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/Pass/PassManager.h>

namespace imvk::graph::vulkan_detail {
namespace {
llvm::SmallVector<bool> presentationSources(mlir::func::FuncOp entry,
                                            size_t storageCount) {
  llvm::SmallVector<bool> sources(storageCount, false);
  for (auto &operand :
       entry.getBody().front().getTerminator()->getOpOperands()) {
    if (!ir::isPresentedOperand(operand))
      continue;
    auto image = operand.get();
    while (image) {
      sources[*ir::storageId(image)] = true;
      auto result = mlir::cast<mlir::OpResult>(image);
      auto *operation = result.getOwner();
      if (mlir::isa<ir::CopyImageOp, ir::BlitImageOp>(operation))
        image = operation->getOperand(0);
      else if (mlir::isa<ir::BarrierOp, ir::AssumeCompatibleFormatOp,
                         ir::AssumeCompatibleExtentsOp>(operation)) {
        auto version = mlir::cast<ir::ImageVersionOpInterface>(operation);
        image = operation->getOperand(
            version.getUpdatedOperand(result.getResultNumber()));
      } else
        break;
    }
  }
  return sources;
}
} // namespace
Runtime::Runtime(const RuntimeEnvironment &environment, CompiledModule compiled,
                 const WorkloadRegistry &registry)
    : m_compiled(std::move(compiled)), m_environment(environment) {
  std::string diagnostics;
  uint64_t diagnosticSource = 0;
  mlir::ScopedDiagnosticHandler handler(
      m_compiled.module().getContext(), [&](mlir::Diagnostic &diagnostic) {
        llvm::raw_string_ostream stream(diagnostics);
        diagnostic.print(stream);
        stream << '\n';
        if (!diagnosticSource &&
            diagnostic.getSeverity() == mlir::DiagnosticSeverity::Error)
          diagnosticSource = debug::sourceNode(diagnostic.getLocation());
        return mlir::success();
      });
  mlir::PassManager verifier(m_compiled.module().getContext());
  verifier.addPass(ir::createVerifyMaterializablePass());
  if (mlir::failed(verifier.run(m_compiled.module())))
    throw RuntimeError(RuntimeError::Code::invalidWorkflow, diagnostics,
                       diagnosticSource);
  auto entry = m_compiled.entry();
  auto resources = ir::readResourcePlan(entry);
  if (mlir::failed(resources))
    throw RuntimeError(RuntimeError::Code::invalidWorkflow, diagnostics,
                       diagnosticSource);
  auto execution = ir::readExecutionPlan(entry);
  if (mlir::failed(execution))
    throw RuntimeError(RuntimeError::Code::invalidWorkflow, diagnostics);
  m_executionPlan = std::move(*execution);
  size_t bufferCount = 1;
  for (const auto &step : m_executionPlan)
    if (step.batch >= 0)
      bufferCount = (std::max)(bufferCount, static_cast<size_t>(step.batch) +
                                                (step.submitAfter ? 2 : 1));
  m_tokens.resize(bufferCount);
  m_commands = FONodeView<CommandBuffers>(m_environment.engine(), bufferCount);
  m_storage.resize(resources->size());
  auto presented = presentationSources(entry, resources->size());
  for (auto &operation : entry.getBody().front()) {
    try {
      if (mlir::isa<ir::MakeImageOp, ir::CloneImageOp>(operation)) {
        auto result = operation.getResult(0);
        addImage(result, (*resources)[*ir::storageId(result)]);
      } else if (auto readback = mlir::dyn_cast<ir::ReadbackImageOp>(operation))
        addReadback(readback);
      else if (auto barrier = mlir::dyn_cast<ir::BarrierOp>(operation))
        addBarrier(barrier);
      else if (mlir::isa<ir::CopyImageOp, ir::BlitImageOp>(operation))
        addTransfer(operation);
      else if (mlir::isa<ir::HostCallOp, ir::RenderPassOp, ir::ComputePassOp,
                         ir::CommandCallOp>(operation))
        addWorkload(operation, registry, presented);
      else if (auto returned =
                   mlir::dyn_cast<mlir::func::ReturnOp>(operation)) {
        for (auto [i, value] : llvm::enumerate(returned.getOperands()))
          m_outputs.emplace(
              entry.getResultAttrOfType<mlir::StringAttr>(i, "imvk.export_name")
                  .getValue()
                  .str(),
              value);
      } else
        addHostOperation(operation);
    } catch (RuntimeError &error) {
      error.attachContext(debug::sourceNode(operation.getLoc()), m_operation);
      throw;
    }
    ++m_operation;
  }
  m_resourceCount = std::ranges::count_if(
      m_storage, [](const auto &storage) { return bool(storage.telemetry); });
}
const MatImage &Runtime::image(llvm::StringRef name) const {
  auto found = m_outputs.find(name.str());
  if (found == m_outputs.end())
    throw RuntimeError(RuntimeError::Code::invalidWorkflow,
                       "unknown image export: " + name.str());
  return image(found->second);
}
const MatImage &Runtime::image(mlir::Value value) const {
  auto *operation = value ? value.getDefiningOp() : nullptr;
  if (!operation ||
      operation->getParentOfType<mlir::ModuleOp>() != m_compiled.module())
    throw RuntimeError(
        RuntimeError::Code::invalidWorkflow,
        "image lookup requires a value owned by this compiled module");
  auto id = ir::storageId(value);
  if (mlir::failed(id) || static_cast<size_t>(*id) >= m_storage.size() ||
      !m_storage[*id].image)
    throw RuntimeError(RuntimeError::Code::invalidWorkflow,
                       "compiled image has no materialized storage");
  return m_storage[*id].image;
}
MatImageView Runtime::imageView(llvm::StringRef name) {
  auto found = m_outputs.find(name.str());
  if (found == m_outputs.end())
    throw RuntimeError(RuntimeError::Code::invalidWorkflow,
                       "unknown image export: " + name.str());
  return view(found->second);
}
MatImageView Runtime::view(mlir::Value value, VkImageViewType type,
                           bool singleMip) {
  auto handle = image(value);
  auto &storage = m_storage[*ir::storageId(value)];
  auto key = (uint64_t{static_cast<uint32_t>(type)} << 1) | uint64_t{singleMip};
  auto found = storage.views.find(key);
  if (found != storage.views.end())
    return found->second;
  auto view = createImageView(m_environment.engine(), handle, type, singleMip);
  storage.views.emplace(key, view);
  return view;
}
void Runtime::run(vkw::BufferRecorder &recorder, const Frame &frame) {
  if (!m_readbacks.empty())
    throw RuntimeError(RuntimeError::Code::unsupportedExecution,
                       "graphs with readbacks require execute(frame)");
  runJobs(frame, [&](Job &job) { std::invoke(job.callback, recorder, frame); });
}
void Runtime::runJobs(const Frame &frame,
                      boost::compat::function_ref<void(Job &)> dispatch) {
  if (&frame.engine() != &m_environment.engine())
    throw RuntimeError(RuntimeError::Code::invalidWorkflow,
                       "graph frame belongs to a different engine");
  if (m_running)
    throw RuntimeError(RuntimeError::Code::invalidWorkflow,
                       "graph runtime is already recording");
  m_running = true;
  auto resetRunning =
      boost::scope::scope_exit([&]() noexcept { m_running = false; });
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();
  const bool profiling = m_profiling;
  auto &current = m_statistics[m_statisticsIndex ^ 1];
  // Finalization also runs during unwinding. Allocate all snapshot storage
  // before invoking user callbacks so it cannot replace their exceptions.
  current.resources.resize(m_resourceCount);
  current.stages.resize(profiling ? m_jobs.size() : 0);
  if (profiling)
    for (size_t i = 0; i != m_jobs.size(); ++i)
      current.stages[i] = m_jobs[i].stage;
  current.acceptedBatchCount = 0;
  current.lastAcceptedSource = 0;
  current.lastAcceptedOperation = 0;
  current.finalTailRecorded = false;
  current.submitMilliseconds = current.waitMilliseconds =
      current.hostMilliseconds = 0;
  current.readbackBytes = current.stagingLiveBytes = 0;
  current.frame = statistics().frame + 1;
  current.succeeded = false;
  current.stagesMeasured = profiling;
  current.frameIntervalMilliseconds = 0;
  current.allocations = current.reallocations = current.liveBytes = 0;
  if (m_previousStart != Clock::time_point{})
    current.frameIntervalMilliseconds =
        std::chrono::duration<double, std::milli>(start - m_previousStart)
            .count();
  m_previousStart = start;
  uint64_t allocations = 0, reallocations = 0;
  for (const auto &storage : m_storage)
    if (storage.telemetry) {
      allocations += storage.telemetry->get()->resource.allocations;
      reallocations += storage.telemetry->get()->resource.reallocations;
    }

  size_t measuredStages = 0;
  auto finish = boost::scope::scope_exit([&]() noexcept {
    current.cpuMilliseconds =
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    finishStatistics(current, allocations, reallocations);
    // Shrinking never allocates; omit stages whose callbacks were not reached.
    current.stages.resize(measuredStages);
    // Publish without moving containers (MSVC Debug moves allocate iterator
    // proxies). The other buffer retains its storage for the following run.
    m_statisticsIndex ^= 1;
  });
  for (auto &job : m_jobs) {
    auto stageStart = profiling ? Clock::now() : Clock::time_point{};
    auto finishStage = boost::scope::scope_exit([&]() noexcept {
      if (profiling) {
        current.stages[measuredStages].cpuMilliseconds =
            std::chrono::duration<double, std::milli>(Clock::now() - stageStart)
                .count();
        ++measuredStages;
      }
    });
    try {
      dispatch(job);
    } catch (RuntimeError &error) {
      error.attachContext(job.stage.source, job.stage.operation);
      throw;
    }
  }
  current.succeeded = true;
}

vkw::SubmitInfo Runtime::execute(const Frame &frame) {
  if (&frame.engine() != &m_environment.engine() || m_running)
    throw RuntimeError(RuntimeError::Code::invalidWorkflow,
                       "invalid owning execution scope");
  frame.engine().claimExecution(frame);
  auto &buffers = m_commands->use(frame);
  std::fill(m_tokens.begin(), m_tokens.end(), SubmissionID{});
  std::optional<vkw::BufferRecorder> recorder;
  size_t batch = 0;
  bool pending = false;
  auto &current = m_statistics[m_statisticsIndex ^ 1];
  using Clock = std::chrono::steady_clock;
  auto ensureRecorder = [&]() -> vkw::BufferRecorder & {
    if (!recorder) {
      m_currentCommands = buffers.at(batch);
      recorder.emplace(buffers[batch],
                       VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
    }
    return *recorder;
  };
  auto submit = [&](const Job &job) {
    recorder.reset();
    if (!pending)
      return;
    vkw::SubmitInfo info;
    info.addCommands(buffers[batch]);
    auto start = Clock::now();
    auto measure = boost::scope::scope_exit([&]() noexcept {
      current.submitMilliseconds +=
          std::chrono::duration<double, std::milli>(Clock::now() - start)
              .count();
    });
    m_tokens[batch] = frame.submit(std::move(info));
    ++current.acceptedBatchCount;
    current.lastAcceptedSource = job.stage.source;
    current.lastAcceptedOperation = job.stage.operation;
    ++batch;
    pending = false;
  };
  auto resetCommands = boost::scope::scope_exit(
      [&]() noexcept { m_currentCommands = VK_NULL_HANDLE; });
  runJobs(frame, [&](Job &job) {
    if (!job.step.waits.empty()) {
      // The compiler placed a cut on the last independent GPU job before this
      // host call.
      if (pending)
        throw RuntimeError(RuntimeError::Code::invalidWorkflow,
                           "missing host dependency boundary");
      auto producer =
          *std::max_element(job.step.waits.begin(), job.step.waits.end());
      if (!m_tokens.at(producer).engine)
        throw RuntimeError(RuntimeError::Code::invalidWorkflow,
                           "readback producer was not submitted");
      auto start = Clock::now();
      auto measure = boost::scope::scope_exit([&]() noexcept {
        current.waitMilliseconds +=
            std::chrono::duration<double, std::milli>(Clock::now() - start)
                .count();
      });
      if (!frame.wait(m_tokens[producer]))
        throw RuntimeError(RuntimeError::Code::unsupportedExecution,
                           "readback fence wait timed out");
    }
    auto hide = boost::scope::scope_exit([&]() noexcept {
      for (const auto &snapshot : job.readbacks)
        snapshot->hide(frame);
    });
    for (const auto &snapshot : job.readbacks)
      snapshot->makeReadable(frame);
    if (job.step.kind != ir::ExecutionKind::host &&
        static_cast<size_t>(job.step.batch) != batch)
      throw RuntimeError(RuntimeError::Code::invalidWorkflow,
                         "execution batch mismatch");
    {
      auto hostStart = job.step.kind == ir::ExecutionKind::host
                           ? Clock::now()
                           : Clock::time_point{};
      auto measureHost = boost::scope::scope_exit([&]() noexcept {
        if (job.step.kind == ir::ExecutionKind::host)
          current.hostMilliseconds += std::chrono::duration<double, std::milli>(
                                          Clock::now() - hostStart)
                                          .count();
      });
      std::invoke(job.callback, ensureRecorder(), frame);
    }
    if (job.step.kind != ir::ExecutionKind::host)
      pending = true;
    if (job.snapshot)
      current.readbackBytes += job.snapshot->byteSize(frame);
    if (job.step.submitAfter)
      submit(job);
  });
  recorder.reset();
  vkw::SubmitInfo tail;
  if (pending) {
    tail.addCommands(buffers[batch]);
    current.finalTailRecorded = true;
  }
  return tail;
}

void Runtime::finishStatistics(RuntimeStatistics &frame, uint64_t allocations,
                               uint64_t reallocations) noexcept {
  size_t index = 0;
  for (const auto &storage : m_storage)
    if (storage.telemetry) {
      auto resource = storage.telemetry->get()->snapshot();
      frame.resources[index++] = resource;
      frame.allocations += resource.allocations;
      frame.reallocations += resource.reallocations;
      frame.liveBytes += resource.liveBytes;
    }
  frame.allocations -= allocations;
  frame.reallocations -= reallocations;
  for (const auto &readback : m_readbacks)
    frame.stagingLiveBytes +=
        readback.telemetry->get()->liveBytes.load(std::memory_order_relaxed);
  frame.peakBytes = (std::max)(statistics().peakBytes, frame.liveBytes);
}
void Runtime::addJob(mlir::Operation &operation, MatNode job) {
  m_jobs.push_back(
      Job{std::move(job),
          StageStatistics{m_operation, debug::sourceNode(operation.getLoc()),
                          operation.getName().getStringRef().str(), 0},
          m_executionPlan[m_operation],
          {},
          {}});
}
void Runtime::dumpResourcePlan(std::ostream &stream) const {
  std::string text;
  llvm::raw_string_ostream output(text);
  m_compiled.module().print(output);
  stream << text;
}
void Runtime::addImage(mlir::OpResult value, const ir::PlannedStorage &plan) {
  auto metadata = ir::imageMetadata(value);
  ImageSources sources{
      host<MatExtents>(metadata.extent), host<MatKind>(metadata.kind),
      host<MatFormat>(metadata.format), host<MatCount>(metadata.layers),
      host<MatCount>(metadata.mips)};
  VkImageCreateInfo info{.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  info.imageType = VK_IMAGE_TYPE_MAX_ENUM;
  if (auto kind = ir::constantUnsigned(metadata.kind))
    info.imageType = static_cast<VkImageType>(*kind - 1);
  if (auto extent = ir::constantExtent(metadata.extent))
    info.extent = {(*extent)[0], (*extent)[1], (*extent)[2]};
  if (auto format = ir::constantFormat(metadata.format))
    info.format = static_cast<VkFormat>(*format);
  if (auto layers = ir::constantUnsigned(metadata.layers))
    info.arrayLayers = static_cast<uint32_t>(*layers);
  if (auto mips = ir::constantUnsigned(metadata.mips))
    info.mipLevels = static_cast<uint32_t>(*mips);
  info.samples = VK_SAMPLE_COUNT_1_BIT;
  info.tiling = VK_IMAGE_TILING_OPTIMAL;
  info.usage = plan.usage;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  AllocationTelemetryRef telemetry(m_environment.engine());
  telemetry->get()->resource.storage = plan.id;
  telemetry->get()->resource.source = debug::sourceNode(value.getLoc());
  telemetry->get()->resource.external = plan.presented;
  m_storage[plan.id].telemetry = telemetry;
  m_storage[plan.id].image =
      createImage(m_environment.engine(), std::move(sources), info,
                  plan.presented, std::move(telemetry));
}
WorkloadRegistry::Record
Runtime::resolveWorkload(mlir::Operation &operation,
                         const WorkloadRegistry &registry) const {
  std::string diagnostics;
  mlir::ScopedDiagnosticHandler handler(
      operation.getContext(), [&](mlir::Diagnostic &diagnostic) {
        llvm::raw_string_ostream stream(diagnostics);
        diagnostic.print(stream);
        stream << '\n';
        return mlir::success();
      });
  auto record = registry.resolve(operation);
  if (mlir::failed(record))
    throw RuntimeError(RuntimeError::Code::missingCallback,
                       std::move(diagnostics));
  return std::move(*record);
}
void Runtime::addHostOperation(mlir::Operation &operation) {
  auto &engine = m_environment.engine();
  auto result = operation.getResult(0);
  if (auto constant = mlir::dyn_cast<mlir::arith::ConstantOp>(operation)) {
    if (auto integer = mlir::dyn_cast<mlir::IntegerAttr>(constant.getValue())) {
      auto value = integer.getValue().getZExtValue();
      if (integer.getType().isInteger(64))
        m_values.try_emplace(result, MatCount(engine, value));
      else
        m_values.try_emplace(result,
                             MatKind(engine, static_cast<uint32_t>(value)));
    } else {
      auto components = *ir::constantExtent(result);
      m_values.try_emplace(
          result, MatExtents(engine, VkExtent3D{components[0], components[1],
                                                components[2]}));
    }
    return;
  }
  if (mlir::isa<ir::FormatOp, ir::FormatExplicitOp>(operation)) {
    m_values.try_emplace(
        result,
        MatFormat(engine, static_cast<VkFormat>(*ir::constantFormat(result))));
    return;
  }
  if (mlir::isa<ir::ScreenExtentOp>(operation)) {
    auto swapchain = engine.swapchain();
    if (!swapchain)
      throw RuntimeError(RuntimeError::Code::unsupportedExecution,
                         "screen extents require a swapchain");
    m_values.try_emplace(
        result, MatExtents(
                    engine,
                    [](FramedEngine &engine, MatHostValueImpl<VkExtent3D> &) {
                      return static_cast<GraphicsEngine &>(engine)
                          .swapchain()
                          .get()
                          .images()
                          .front()
                          .rawExtents();
                    },
                    FOUses{std::move(swapchain)}));
    return;
  }
  if (auto infer = mlir::dyn_cast<ir::InferImageKindOp>(operation)) {
    auto extent = host<MatExtents>(infer.getExtent());
    m_values.try_emplace(
        result, MatKind(
                    engine,
                    [extent](FramedEngine &, MatHostValueImpl<uint32_t> &) {
                      auto value = extent->get();
                      return value.depth > 1 ? 3u : value.height > 1 ? 2u : 1u;
                    },
                    FOUses{extent}));
    return;
  }
  if (mlir::isa<mlir::arith::DivUIOp, mlir::arith::MaxUIOp>(operation)) {
    auto a = host<MatExtents>(operation.getOperand(0)),
         b = host<MatExtents>(operation.getOperand(1));
    bool divide = mlir::isa<mlir::arith::DivUIOp>(operation);
    m_values.try_emplace(
        result,
        MatExtents(
            engine,
            [a, b, divide](FramedEngine &, MatHostValueImpl<VkExtent3D> &) {
              auto left = a->get(), right = b->get();
              if (divide && (!right.width || !right.height || !right.depth))
                throw RuntimeError(
                    RuntimeError::Code::invalidDynamicValue,
                    "unsigned extent division requires nonzero components");
              if (divide)
                return VkExtent3D{left.width / right.width,
                                  left.height / right.height,
                                  left.depth / right.depth};
              return VkExtent3D{(std::max)(left.width, right.width),
                                (std::max)(left.height, right.height),
                                (std::max)(left.depth, right.depth)};
            },
            FOUses{a, b}));
    return;
  }
  mlir::Value expression;
  if (auto query = mlir::dyn_cast<ir::ImageExtentOp>(operation))
    expression = ir::imageMetadata(query.getImage()).extent;
  else if (auto query = mlir::dyn_cast<ir::ImageKindOp>(operation))
    expression = ir::imageMetadata(query.getImage()).kind;
  else if (auto query = mlir::dyn_cast<ir::ImageFormatOp>(operation))
    expression = ir::imageMetadata(query.getImage()).format;
  else if (auto query = mlir::dyn_cast<ir::ImageLayersOp>(operation))
    expression = ir::imageMetadata(query.getImage()).layers;
  else if (auto query = mlir::dyn_cast<ir::ImageMipsOp>(operation))
    expression = ir::imageMetadata(query.getImage()).mips;
  auto found = m_values.find(expression);
  if (!expression || found == m_values.end())
    throw RuntimeError(RuntimeError::Code::unsupportedExecution,
                       "unsupported compiled host operation");
  m_values.try_emplace(result, found->second);
}
} // namespace imvk::graph::vulkan_detail

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
