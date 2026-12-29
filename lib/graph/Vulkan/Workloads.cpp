#include "Runtime.hpp"
#include "imvk/graph/WorkloadRegistry.hpp"

namespace imvk::graph::vulkan_detail {
namespace {
VkAttachmentLoadOp loadOp(ir::LoadOp load) {
  switch (load) {
  case ir::LoadOp::load:
    return VK_ATTACHMENT_LOAD_OP_LOAD;
  case ir::LoadOp::clear:
    return VK_ATTACHMENT_LOAD_OP_CLEAR;
  case ir::LoadOp::dontCare:
    return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  }
  return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
}
} // namespace
void Runtime::addWorkload(mlir::Operation &operation,
                          const WorkloadRegistry &registry) {
  auto symbol = operation.getAttrOfType<mlir::FlatSymbolRefAttr>("callee")
                    .getValue()
                    .str();
  auto record = resolveWorkload(operation, registry);
  auto &engine = m_environment.engine();
  if (record.contract.kind == ir::WorkloadKind::host) {
    auto materializeHost = [&]<HostResult T>(T initial) {
      typename HostContext<T>::RuntimeInfo info;
      auto context = std::get<decltype(HostContext<T>::materialize)>(
          record.factory)(m_environment, info);
      if (!context)
        throw RuntimeError(RuntimeError::Code::missingCallback,
                           "host factory returned null: @" + symbol);
      MatHostValue<T> value(engine, initial);
      m_values.try_emplace(operation.getResult(0), value);
      addJob(operation,
             [context = std::move(context), value = std::move(value)](
                 vkw::BufferRecorder &, const Frame &frame) {
               auto current = context->onHost(frame);
               if constexpr (std::same_as<T, VkFormat>)
                 if (!ir::isSupportedFormat(static_cast<uint32_t>(current)))
                   throw RuntimeError(
                       RuntimeError::Code::invalidDynamicValue,
                       "host producer returned an unsupported image format");
               if (value->get() != current)
                 value.reset(frame.engine(), current);
             });
    };
    if (record.contract.hostResult == ir::HostResultKind::integer)
      materializeHost(uint64_t{0});
    else
      materializeHost(VK_FORMAT_UNDEFINED);
    return;
  }
  std::vector<MatImage> images;
  std::vector<MatImageView> views;
  boost::container::small_vector<MatDescriptor, 2> descriptors;
  for (auto [i, binding] : llvm::enumerate(record.contract.bindings)) {
    auto value = operation.getOperand(i);
    auto handle = image(value);
    images.push_back(handle);
    if (auto attachment = std::get_if<ir::AttachmentContract>(&binding)) {
      auto type = attachment->view == ir::ViewType::any
                      ? VK_IMAGE_VIEW_TYPE_MAX_ENUM
                      : static_cast<VkImageViewType>(attachment->view);
      views.push_back(view(value, type, true));
    } else if (auto descriptor =
                   std::get_if<ir::DescriptorContract>(&binding)) {
      auto type = descriptor->view == ir::ViewType::any
                      ? VK_IMAGE_VIEW_TYPE_MAX_ENUM
                      : static_cast<VkImageViewType>(descriptor->view);
      auto handleView = view(
          value, type, descriptor->kind == ir::DescriptorKind::storageImage);
      views.push_back(handleView);
      descriptors.push_back(
          createDescriptor(engine, handle, handleView, *descriptor));
    } else
      views.emplace_back();
  }
  if (record.contract.kind == ir::WorkloadKind::command) {
    auto action = std::get<WorkloadRegistry::CommandFactory>(record.factory)(
        m_environment, std::span<const MatImage>(images));
    if (!action)
      throw RuntimeError(RuntimeError::Code::missingCallback,
                         "command factory returned no recorder: @" + symbol);
    addJob(operation, std::move(action));
    return;
  }
  if (record.contract.kind == ir::WorkloadKind::compute) {
    ComputeContext::RuntimeInfo info;
    info.descriptors = std::move(descriptors);
    auto context = std::get<WorkloadRegistry::ComputeFactory>(record.factory)(
        m_environment, info);
    if (!context)
      throw RuntimeError(RuntimeError::Code::missingCallback,
                         "compute factory returned null: @" + symbol);
    addJob(operation,
           [context = std::move(context)](auto &recorder, const Frame &frame) {
             auto pass = recorder.beginComputePass();
             context->onCompute(pass, frame);
           });
    return;
  }
  size_t attachmentCount = 0;
  while (attachmentCount != record.contract.bindings.size() &&
         std::holds_alternative<ir::AttachmentContract>(
             record.contract.bindings[attachmentCount]))
    ++attachmentCount;
  if (!attachmentCount)
    throw RuntimeError(RuntimeError::Code::invalidWorkflow,
                       "render workload requires an attachment");
  auto reference = images.front();
  for (size_t i = 0; i != attachmentCount; ++i)
    if (images[i]->type() == fon_type::ext)
      reference = images[i];
  Scene::RuntimeInfo runtimeInfo;
  boost::container::small_vector<ir::AttachmentContract, 2> attachmentBindings;
  boost::container::small_vector<MatFormat, 2> formats;
  for (size_t i = 0; i != attachmentCount; ++i) {
    runtimeInfo.attachments.push_back({images[i]});
    formats.push_back(
        host<MatFormat>(ir::imageMetadata(operation.getOperand(i)).format));
    attachmentBindings.push_back(
        std::get<ir::AttachmentContract>(record.contract.bindings[i]));
  }
  runtimeInfo.renderingInfo = RenderingInfo(
      engine, std::span<const MatFormat>(formats),
      std::span<const ir::AttachmentContract>(attachmentBindings));
  runtimeInfo.framebufferInfo = FramebufferInfo(engine, reference);
  runtimeInfo.descriptors = std::move(descriptors);
  auto scene = std::get<WorkloadRegistry::RenderFactory>(record.factory)(
      m_environment, runtimeInfo);
  if (!scene)
    throw RuntimeError(RuntimeError::Code::missingCallback,
                       "render factory returned null: @" + symbol);
  images.resize(attachmentCount);
  views.resize(attachmentCount);
  auto bindings = std::move(record.contract.bindings);
  addJob(operation, [scene = std::move(scene), images = std::move(images),
                     views = std::move(views), bindings = std::move(bindings),
                     reference = std::move(reference), attachmentCount](
                        vkw::BufferRecorder &recorder, const Frame &frame) {
    for (const auto &image : images)
      image->useImage(frame);
    auto extent = reference->info().extent;
    for (const auto &image : images) {
      auto other = image->info().extent;
      if (other.width < extent.width || other.height < extent.height)
        throw RuntimeError(RuntimeError::Code::invalidDynamicValue,
                           "render area exceeds an attachment extent");
    }
    vkw::RenderingInfo info;
    for (size_t i = 0; i != attachmentCount; ++i) {
      auto binding = std::get<ir::AttachmentContract>(bindings[i]);
      VkRenderingAttachmentInfo attachment{
          .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
      attachment.imageView = views[i]->useView(frame);
      attachment.imageLayout = static_cast<VkImageLayout>(binding.use.layout);
      attachment.loadOp = loadOp(binding.load);
      attachment.storeOp = binding.store == ir::StoreOp::store
                               ? VK_ATTACHMENT_STORE_OP_STORE
                               : VK_ATTACHMENT_STORE_OP_DONT_CARE;
      if (binding.role == ir::AttachmentRole::color) {
        std::copy(binding.clear.begin(), binding.clear.end(),
                  attachment.clearValue.color.float32);
        info.addColorAttachment(attachment, false);
      } else {
        attachment.clearValue.depthStencil.depth = binding.clear[0];
        info.addDepthAttachment(attachment);
      }
    }
    VkRect2D area{{0, 0}, {extent.width, extent.height}};
    info.setRenderArea(area);
    auto pass = recorder.beginRenderPass(info);
    VkViewport viewport{0,
                        0,
                        static_cast<float>(extent.width),
                        static_cast<float>(extent.height),
                        0,
                        1};
    pass.setViewports({&viewport, 1});
    pass.setScissors({&area, 1});
    scene->onDraw(pass, frame);
  });
}
} // namespace imvk::graph::vulkan_detail
