#include "Runtime.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/Debug.hpp"
#include "imvk/graph/Transforms/Metadata.hpp"
#include "imvk/graph/Transforms/Passes.hpp"
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/Pass/PassManager.h>

namespace imvk::graph::vulkan_detail {
Runtime::Runtime(const MaterializationEnvironment &environment,
                 CompiledModule compiled, const WorkloadRegistry &registry)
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
    throw MaterializationError(MaterializationError::Code::invalidWorkflow,
                               diagnostics, diagnosticSource);
  auto entry = m_compiled.entry();
  auto resources = ir::readResourcePlan(entry);
  if (mlir::failed(resources))
    throw MaterializationError(MaterializationError::Code::invalidWorkflow,
                               diagnostics, diagnosticSource);
  m_storage.resize(resources->size());
  for (auto &operation : entry.getBody().front()) {
    try {
      if (mlir::isa<ir::MakeImageOp, ir::CloneImageOp>(operation)) {
        auto result = operation.getResult(0);
        addImage(result, (*resources)[*ir::storageId(result)]);
      } else if (auto barrier = mlir::dyn_cast<ir::BarrierOp>(operation))
        addBarrier(barrier);
      else if (mlir::isa<ir::CopyImageOp, ir::BlitImageOp>(operation))
        addTransfer(operation);
      else if (mlir::isa<ir::RenderPassOp, ir::ComputePassOp,
                         ir::CommandCallOp>(operation))
        addWorkload(operation, registry);
      else if (auto returned =
                   mlir::dyn_cast<mlir::func::ReturnOp>(operation)) {
        for (auto [i, value] : llvm::enumerate(returned.getOperands()))
          m_outputs.emplace(
              entry.getResultAttrOfType<mlir::StringAttr>(i, "imvk.export_name")
                  .getValue()
                  .str(),
              value);
      } else
        addHostOperation(operation, registry);
    } catch (MaterializationError &error) {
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
    throw MaterializationError(MaterializationError::Code::invalidWorkflow,
                               "unknown image export: " + name.str());
  return image(found->second);
}
const MatImage &Runtime::image(mlir::Value value) const {
  auto *operation = value ? value.getDefiningOp() : nullptr;
  if (!operation ||
      operation->getParentOfType<mlir::ModuleOp>() != m_compiled.module())
    throw MaterializationError(
        MaterializationError::Code::invalidWorkflow,
        "image lookup requires a value owned by this compiled module");
  auto id = ir::storageId(value);
  if (mlir::failed(id) || static_cast<size_t>(*id) >= m_storage.size() ||
      !m_storage[*id].image)
    throw MaterializationError(MaterializationError::Code::invalidWorkflow,
                               "compiled image has no materialized storage");
  return m_storage[*id].image;
}
MatImageView Runtime::view(llvm::StringRef name) {
  auto found = m_outputs.find(name.str());
  if (found == m_outputs.end())
    throw MaterializationError(MaterializationError::Code::invalidWorkflow,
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
  if (&frame.engine() != &m_environment.engine())
    throw MaterializationError(MaterializationError::Code::invalidWorkflow,
                               "graph frame belongs to a different engine");
  if (m_running)
    throw MaterializationError(MaterializationError::Code::invalidWorkflow,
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
      std::invoke(job.callback, recorder, frame);
    } catch (MaterializationError &error) {
      error.attachContext(job.stage.source, job.stage.operation);
      throw;
    }
  }
  current.succeeded = true;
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
  frame.peakBytes = (std::max)(statistics().peakBytes, frame.liveBytes);
}
void Runtime::addJob(mlir::Operation &operation, MatNode job) {
  m_jobs.emplace_back(
      std::move(job),
      StageStatistics{m_operation, debug::sourceNode(operation.getLoc()),
                      operation.getName().getStringRef().str(), 0});
}
void Runtime::dump(std::ostream &stream) const {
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
  MatAllocationTelemetry telemetry(m_environment.engine());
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
    throw MaterializationError(MaterializationError::Code::missingCallback,
                               std::move(diagnostics));
  return std::move(*record);
}
void Runtime::addHostOperation(mlir::Operation &operation,
                               const WorkloadRegistry &registry) {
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
      throw MaterializationError(
          MaterializationError::Code::unsupportedExecution,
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
  if (auto call = mlir::dyn_cast<ir::HostCallOp>(operation)) {
    auto record = resolveWorkload(*call, registry);
    if (result.getType().isInteger(64)) {
      MatCount value(engine, uint64_t{0});
      m_values.try_emplace(result, value);
      addJob(operation, [value, record = std::move(record)](
                            vkw::BufferRecorder &, const Frame &frame) {
        auto current =
            std::get<WorkloadRegistry::HostInteger>(record.factory)();
        if (value->get() != current)
          value.reset(frame.engine(), current);
      });
    } else {
      MatFormat value(engine, VK_FORMAT_UNDEFINED);
      m_values.try_emplace(result, value);
      addJob(operation, [value, record = std::move(record)](
                            vkw::BufferRecorder &, const Frame &frame) {
        auto current = std::get<WorkloadRegistry::HostFormat>(record.factory)();
        if (!ir::isSupportedFormat(current))
          throw MaterializationError(
              MaterializationError::Code::invalidDynamicValue,
              "host producer returned an unsupported image format");
        auto format = static_cast<VkFormat>(current);
        if (value->get() != format)
          value.reset(frame.engine(), format);
      });
    }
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
                throw MaterializationError(
                    MaterializationError::Code::invalidDynamicValue,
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
    throw MaterializationError(MaterializationError::Code::unsupportedExecution,
                               "unsupported compiled host operation");
  m_values.try_emplace(result, found->second);
}
} // namespace imvk::graph::vulkan_detail

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
