#include "Runtime.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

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
  mlir::ScopedDiagnosticHandler handler(
      m_compiled.module().getContext(), [&](mlir::Diagnostic &diagnostic) {
        llvm::raw_string_ostream stream(diagnostics);
        diagnostic.print(stream);
        stream << '\n';
        return mlir::success();
      });
  mlir::PassManager verifier(m_compiled.module().getContext());
  verifier.addPass(ir::createVerifyMaterializablePass());
  if (mlir::failed(verifier.run(m_compiled.module())))
    throw MaterializationError(MaterializationError::Code::invalidWorkflow,
                               diagnostics);
  auto entry = m_compiled.entry();
  auto snapshot = registry.snapshot(entry);
  if (mlir::failed(snapshot))
    throw MaterializationError(MaterializationError::Code::missingCallback,
                               diagnostics);
  m_workloads = std::move(*snapshot);
  auto resources = ir::readResourcePlan(entry);
  if (mlir::failed(resources))
    throw MaterializationError(MaterializationError::Code::invalidWorkflow,
                               diagnostics);
  m_storage.resize(resources->size());
  for (auto &operation : entry.getBody().front()) {
    if (mlir::isa<ir::MakeImageOp, ir::CloneImageOp>(operation)) {
      auto result = operation.getResult(0);
      addImage(result, (*resources)[*ir::storageId(result)]);
    } else if (auto barrier = mlir::dyn_cast<ir::BarrierOp>(operation))
      addBarrier(barrier);
    else if (mlir::isa<ir::CopyImageOp, ir::BlitImageOp>(operation))
      addTransfer(operation);
    else if (mlir::isa<ir::RenderPassOp, ir::ComputePassOp, ir::CommandCallOp>(
                 operation))
      addWorkload(operation);
    else if (auto returned = mlir::dyn_cast<mlir::func::ReturnOp>(operation)) {
      for (auto [i, value] : llvm::enumerate(returned.getOperands()))
        m_outputs.emplace(
            entry.getResultAttrOfType<mlir::StringAttr>(i, "imvk.export_name")
                .getValue()
                .str(),
            value);
    } else if (!mlir::isa<ir::PresentOp>(operation))
      addHostOperation(operation);
  }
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
  for (auto &job : m_jobs) {
    frame.engine().retainForFrame(frame, job);
    (*job)(recorder, frame);
  }
}
void Runtime::addJob(mlir::Operation &operation, MatNode job) {
  std::string location;
  llvm::raw_string_ostream stream(location);
  operation.getLoc().print(stream);
  m_jobs.emplace_back(std::make_shared<MatNode>(
      [location = std::move(location), job = std::move(job)](
          vkw::BufferRecorder &recorder, const Frame &frame) mutable {
        try {
          job(recorder, frame);
        } catch (const MaterializationError &error) {
          throw MaterializationError(error.code(),
                                     location + ": " + error.what());
        }
      }));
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
  m_storage[plan.id].image = createImage(
      m_environment.engine(), std::move(sources), info, plan.presented);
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
  if (auto format = mlir::dyn_cast<ir::FormatConstantOp>(operation)) {
    m_values.try_emplace(
        result,
        MatFormat(engine, static_cast<VkFormat>(format.getValue().getValue())));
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
    auto record = m_workloads.at(call.getCallee().str());
    if (result.getType().isInteger(64)) {
      MatCount value(engine, uint64_t{0});
      m_values.try_emplace(result, value);
      addJob(operation,
             [value, record](vkw::BufferRecorder &, const Frame &frame) {
               auto current =
                   std::get<WorkloadRegistry::HostInteger>(record->factory)();
               if (value->get() != current)
                 value.reset(frame.engine(), current);
             });
    } else {
      MatFormat value(engine, VK_FORMAT_UNDEFINED);
      m_values.try_emplace(result, value);
      addJob(operation,
             [value, record](vkw::BufferRecorder &, const Frame &frame) {
               auto current =
                   std::get<WorkloadRegistry::HostFormat>(record->factory)();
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
