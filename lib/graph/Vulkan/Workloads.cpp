#include "Runtime.hpp"

namespace imvk::graph::vulkan_detail {
namespace {
struct ImageSignature {
  VkFormat format;
  VkImageType kind;
  std::array<uint32_t, 3> extent;
  uint32_t layers, mips;
  VkImageUsageFlags usage;
  bool operator==(const ImageSignature &) const = default;
};
std::vector<ImageSignature>
prepareImages(const std::vector<MatImage> &images,
              const std::vector<MatImageView> &views, const Frame &frame) {
  std::vector<ImageSignature> signature;
  for (const auto &image : images) {
    image->useImage(frame);
    const auto &info = image->info();
    signature.push_back(
        {info.format,
         info.imageType,
         {info.extent.width, info.extent.height, info.extent.depth},
         info.arrayLayers,
         info.mipLevels,
         info.usage});
  }
  for (const auto &view : views)
    if (view)
      view->useView(frame);
  return signature;
}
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
void Runtime::addWorkload(mlir::Operation &operation) {
  auto symbol = operation.getAttrOfType<mlir::FlatSymbolRefAttr>("callee")
                    .getValue()
                    .str();
  auto record = m_workloads.at(symbol);
  auto &engine = m_environment.engine();
  std::vector<MatImage> images;
  std::vector<MatImageView> views;
  boost::container::small_vector<Scene::MaterializedDescriptor, 2> descriptors;
  for (auto [i, binding] : llvm::enumerate(record->contract.bindings)) {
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
  auto *environment = &m_environment;
  if (record->contract.kind == ir::WorkloadKind::command) {
    addJob(operation,
           [record, images = std::move(images), views = std::move(views),
            environment, signature = std::vector<ImageSignature>{},
            action = std::shared_ptr<MatNode>{},
            symbol](vkw::BufferRecorder &recorder, const Frame &frame) mutable {
             auto current = prepareImages(images, views, frame);
             if (!action || current != signature) {
               auto candidate =
                   std::get<WorkloadRegistry::CommandFactory>(record->factory)(
                       *environment, std::span<const MatImage>(images));
               if (!candidate)
                 throw MaterializationError(
                     MaterializationError::Code::missingCallback,
                     "command factory returned no recorder: @" + symbol);
               action = std::make_shared<MatNode>(std::move(candidate));
               signature = std::move(current);
             }
             frame.engine().retainForFrame(frame, action);
             (*action)(recorder, frame);
           });
    return;
  }
  if (record->contract.kind == ir::WorkloadKind::compute) {
    addJob(operation,
           [record, images = std::move(images), views = std::move(views),
            descriptors = std::move(descriptors), environment,
            signature = std::vector<ImageSignature>{},
            context = std::shared_ptr<MatComputeContext>{},
            symbol](vkw::BufferRecorder &recorder, const Frame &frame) mutable {
             auto current = prepareImages(images, views, frame);
             if (!context || current != signature) {
               ComputeContext::MaterializationInfo info;
               info.descriptors = descriptors;
               auto candidate = std::get<WorkloadRegistry::ComputeFactory>(
                   record->factory)(*environment, info);
               if (!candidate)
                 throw MaterializationError(
                     MaterializationError::Code::missingCallback,
                     "compute factory returned null: @" + symbol);
               context = std::move(candidate);
               signature = std::move(current);
             }
             frame.engine().retainForFrame(frame, context);
             auto pass = recorder.beginComputePass();
             context->onCompute(pass, frame);
           });
    return;
  }
  addJob(operation, [record, images = std::move(images),
                     views = std::move(views),
                     descriptors = std::move(descriptors), environment,
                     signature = std::vector<ImageSignature>{},
                     scene = std::shared_ptr<MatScene>{},
                     symbol](vkw::BufferRecorder &recorder,
                             const Frame &frame) mutable {
    auto current = prepareImages(images, views, frame);
    size_t attachmentCount = 0;
    while (attachmentCount != record->contract.bindings.size() &&
           std::holds_alternative<ir::AttachmentContract>(
               record->contract.bindings[attachmentCount]))
      ++attachmentCount;
    if (!attachmentCount)
      throw MaterializationError(MaterializationError::Code::invalidWorkflow,
                                 "render workload requires an attachment");
    auto reference = images.front();
    for (size_t i = 0; i != attachmentCount; ++i)
      if (images[i]->type() == fon_type::ext)
        reference = images[i];
    auto extent = reference->info().extent;
    for (size_t i = 0; i != attachmentCount; ++i) {
      auto other = images[i]->info().extent;
      if (other.width < extent.width || other.height < extent.height)
        throw MaterializationError(
            MaterializationError::Code::invalidDynamicValue,
            "render area exceeds an attachment extent");
    }
    if (!scene || current != signature) {
      Scene::MaterializationInfo info;
      for (size_t i = 0; i != attachmentCount; ++i) {
        auto binding =
            std::get<ir::AttachmentContract>(record->contract.bindings[i]);
        info.attachments.push_back({images[i]});
        auto format = images[i]->info().format;
        if (binding.role == ir::AttachmentRole::color)
          info.renderingInfo.addColorAttachment(format, false);
        else if (binding.role == ir::AttachmentRole::depth)
          info.renderingInfo.addDepthAttachment(format);
      }
      info.framebufferInfo = FramebufferInfo(environment->engine(), reference);
      info.descriptors = descriptors;
      auto candidate = std::get<WorkloadRegistry::RenderFactory>(
          record->factory)(*environment, info);
      if (!candidate)
        throw MaterializationError(MaterializationError::Code::missingCallback,
                                   "render factory returned null: @" + symbol);
      scene = std::move(candidate);
      signature = std::move(current);
    }
    frame.engine().retainForFrame(frame, scene);
    vkw::RenderingInfo info;
    for (size_t i = 0; i != attachmentCount; ++i) {
      auto binding =
          std::get<ir::AttachmentContract>(record->contract.bindings[i]);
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
