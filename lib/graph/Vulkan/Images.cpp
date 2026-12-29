#include "Runtime.hpp"
#include "imvk/graph/ImageSupport.hpp"
#include "imvk/graph/detail/ImageView.hpp"

namespace imvk::graph::vulkan_detail {
namespace {
VkImageCreateInfo resolveInfo(VkImageCreateInfo info,
                              const ImageSources &sources) {
  auto kind = sources.kind->get();
  auto layers = sources.layers->get(), mips = sources.mips->get();
  if (kind < 1 || kind > 3 || !layers || !mips || layers > UINT32_MAX ||
      mips > UINT32_MAX)
    throw MaterializationError(
        MaterializationError::Code::invalidDynamicValue,
        "image kind or subresource counts are outside their supported range");
  info.imageType = static_cast<VkImageType>(kind - 1);
  info.extent = sources.extent->get();
  info.format = sources.format->get();
  info.arrayLayers = static_cast<uint32_t>(layers);
  info.mipLevels = static_cast<uint32_t>(mips);
  if (auto reason = invalidImageParameters(info))
    throw MaterializationError(MaterializationError::Code::invalidDynamicValue,
                               std::string(*reason));
  auto depth = imageAspectMask(info.format) == VK_IMAGE_ASPECT_DEPTH_BIT;
  if ((depth && (info.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) ||
      (!depth && (info.usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)))
    throw MaterializationError(
        MaterializationError::Code::invalidDynamicValue,
        "image format aspects disagree with attachment usage");
  return info;
}
void validateDevice(vkw::Device &device, const VkImageCreateInfo &info) {
  VkImageFormatProperties properties{};
  auto result =
      device.parent().core<1, 0>().vkGetPhysicalDeviceImageFormatProperties(
          device.physicalDevice(), info.format, info.imageType, info.tiling,
          info.usage, info.flags, &properties);
  if (result == VK_ERROR_FORMAT_NOT_SUPPORTED)
    throw MaterializationError(
        MaterializationError::Code::unsupportedExecution,
        "device does not support the planned image format/type/usage");
  using vkw::postError;
  using vkw::VulkanError;
  VK_CHECK_RESULT(result);
  if (info.extent.width > properties.maxExtent.width ||
      info.extent.height > properties.maxExtent.height ||
      info.extent.depth > properties.maxExtent.depth ||
      info.arrayLayers > properties.maxArrayLayers ||
      info.mipLevels > properties.maxMipLevels ||
      !(properties.sampleCounts & VK_SAMPLE_COUNT_1_BIT))
    throw MaterializationError(
        MaterializationError::Code::unsupportedExecution,
        "planned image exceeds the device's image limits");
}
void updateInfo(AllocationTelemetry &telemetry, const VkImageCreateInfo &info) {
  auto &resource = telemetry.resource;
  resource.format = info.format;
  resource.extent = {info.extent.width, info.extent.height, info.extent.depth};
  resource.layers = info.arrayLayers;
  resource.mips = info.mipLevels;
}
class ImageAllocation : public vkw::Allocation<VkImage> {
public:
  ImageAllocation(vkw::DeviceAllocator &allocator,
                  const vkw::AllocationCreateInfo &allocation,
                  const VkImageCreateInfo &info, AllocationTelemetry &telemetry,
                  bool replacement)
      : vkw::Allocation<VkImage>(allocator, allocation, info),
        m_telemetry(&telemetry), m_bytes(allocationSize()) {
    auto &resource = telemetry.resource;
    ++resource.allocations;
    resource.reallocations += replacement;
    telemetry.liveAllocations.fetch_add(1, std::memory_order_relaxed);
    auto live =
        telemetry.liveBytes.fetch_add(m_bytes, std::memory_order_relaxed) +
        m_bytes;
    resource.peakBytes = (std::max)(resource.peakBytes, live);
  }
  ImageAllocation(ImageAllocation &&other) noexcept
      : vkw::Allocation<VkImage>(std::move(other)),
        m_telemetry(std::exchange(other.m_telemetry, nullptr)),
        m_bytes(other.m_bytes) {}
  ImageAllocation &operator=(ImageAllocation &&other) noexcept {
    if (this != &other) {
      vkw::Allocation<VkImage>::operator=(std::move(other));
      releaseTelemetry();
      m_telemetry = std::exchange(other.m_telemetry, nullptr);
      m_bytes = other.m_bytes;
    }
    return *this;
  }
  ~ImageAllocation() { releaseTelemetry(); }
  operator VkImage() const noexcept { return handle(); }

private:
  void releaseTelemetry() noexcept {
    if (m_telemetry) {
      m_telemetry->liveAllocations.fetch_sub(1, std::memory_order_relaxed);
      m_telemetry->liveBytes.fetch_sub(m_bytes, std::memory_order_relaxed);
    }
  }
  // The image's FOUses edge queues this payload before the telemetry payload.
  // No frame handles are copied or released by the garbage collector.
  AllocationTelemetry *m_telemetry;
  uint64_t m_bytes;
};
class RegularImage final
    : public FONode<ImageAllocation, fon_type::swap, RegularImage>,
      public MatImageBase {
public:
  RegularImage(FramedEngine &engine, ImageSources sources,
               VkImageCreateInfo info, MatAllocationTelemetry telemetry)
      : FONode(engine, FOUses{sources.extent, sources.kind, sources.format,
                              sources.layers, sources.mips, telemetry}),
        MatImageBase(fon_type::swap), m_sources(std::move(sources)),
        m_info(info), m_telemetry(std::move(telemetry)),
        m_constructed(engine.getFIFCount(), false) {}
  FOReconstructible &node() override { return *this; }
  VkImage image(FrameID id) const override { return get(id); }
  VkImage useImage(const Frame &frame) override { return use(frame); }
  const VkImageCreateInfo &info() const override { return m_info; }
  ImageAllocation constructNew(FramedEngine &engine, FrameID frame) {
    m_info = resolveInfo(m_info, m_sources);
    validateDevice(engine.context().device(), m_info);
    vkw::AllocationCreateInfo allocation{.usage = VMA_MEMORY_USAGE_GPU_ONLY};
    auto &telemetry = *m_telemetry->get();
    updateInfo(telemetry, m_info);
    bool replacement = m_constructed[frame];
    ImageAllocation result(engine.context().getDeviceAllocator(), allocation,
                           m_info, telemetry, replacement);
    m_constructed[frame] = true;
    return result;
  }
  void onUseAction(const Frame &, ImageAllocation &) {}

private:
  ImageSources m_sources;
  VkImageCreateInfo m_info;
  MatAllocationTelemetry m_telemetry;
  boost::container::small_vector<bool, 2> m_constructed;
};
void intrusive_ptr_add_ref(RegularImage *image) {
  intrusive_ptr_add_ref(static_cast<FONodeBase *>(image));
}
void intrusive_ptr_release(RegularImage *image) {
  intrusive_ptr_release(static_cast<FONodeBase *>(image));
}

class PresentedImage final
    : public FONode<VkImage, fon_type::ext, PresentedImage>,
      public MatImageBase {
public:
  PresentedImage(GraphicsEngine &engine, ImageSources sources,
                 VkImageCreateInfo info, MatAllocationTelemetry telemetry)
      : FONode(engine,
               FOUses{engine.swapchain(), sources.extent, sources.kind,
                      sources.format, sources.layers, sources.mips, telemetry}),
        MatImageBase(fon_type::ext), m_sources(std::move(sources)),
        m_info(info), m_telemetry(std::move(telemetry)) {
    if (!engine.swapchain())
      throw MaterializationError(
          MaterializationError::Code::unsupportedExecution,
          "presentation requires a swapchain");
    engine.setSwapchainUsage(info.usage);
  }
  FOReconstructible &node() override { return *this; }
  VkImage image(FrameID id) const override { return get(id); }
  VkImage useImage(const Frame &frame) override { return use(frame); }
  const VkImageCreateInfo &info() const override { return m_info; }
  unsigned getExtIndex(const Frame &frame) const {
    return static_cast<GraphicsEngine &>(frame.engine())
        .swapchain()
        .get()
        .currentImage();
  }
  void onUseAction(const Frame &, VkImage &) {}
  void constructNew(FramedEngine &engine,
                    boost::container::small_vector_base<VkImage> &objects) {
    auto &swapchain = static_cast<GraphicsEngine &>(engine).swapchain().get();
    auto expected = resolveInfo(m_info, m_sources);
    const auto &actual = swapchain.images().front().fullInfo();
    if (expected.format != actual.format ||
        expected.imageType != actual.imageType ||
        expected.extent.width != actual.extent.width ||
        expected.extent.height != actual.extent.height ||
        expected.extent.depth != actual.extent.depth ||
        expected.arrayLayers != actual.arrayLayers ||
        expected.mipLevels != actual.mipLevels ||
        expected.samples != actual.samples ||
        (expected.usage & actual.usage) != expected.usage)
      throw MaterializationError(
          MaterializationError::Code::invalidDynamicValue,
          "presented image metadata/usage does not match the actual swapchain");
    m_info = actual;
    updateInfo(*m_telemetry->get(), m_info);
    for (auto &image : swapchain.images())
      objects.push_back(image.operator VkImage());
  }

private:
  ImageSources m_sources;
  VkImageCreateInfo m_info;
  MatAllocationTelemetry m_telemetry;
};
void intrusive_ptr_add_ref(PresentedImage *image) {
  intrusive_ptr_add_ref(static_cast<FONodeBase *>(image));
}
void intrusive_ptr_release(PresentedImage *image) {
  intrusive_ptr_release(static_cast<FONodeBase *>(image));
}

class ImageView {
public:
  ImageView(const vkw::Device &device, VkImageView view)
      : m_view(view, Deleter{device}) {}
  operator VkImageView() const noexcept { return m_view.get(); }

private:
  struct Deleter {
    vkw::StrongReference<const vkw::Device> device;
    void operator()(VkImageView view) const {
      if (view)
        device.get().core<1, 0>().vkDestroyImageView(device.get(), view,
                                                     vkw::HostAllocator::get());
    }
  };
  std::unique_ptr<VkImageView_T, Deleter> m_view;
};
VkImageViewCreateInfo viewInfo(MatImageBase &image, FrameID index,
                               VkImageViewType type, bool singleMip) {
  const auto &info = image.info();
  if (!(info.usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)))
    throw MaterializationError(
        MaterializationError::Code::unsupportedExecution,
        "planned image usage does not permit an image view");
  if (type == VK_IMAGE_VIEW_TYPE_MAX_ENUM)
    type = imageViewTypeForImage(info);
  if (imageTypeForViewType(type) != info.imageType ||
      !imageViewTypeAcceptsLayers(type, info.arrayLayers))
    throw MaterializationError(
        MaterializationError::Code::invalidDynamicValue,
        "image kind/layers cannot satisfy the requested view");
  VkImageViewCreateInfo result{.sType =
                                   VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  result.image = image.image(index);
  result.viewType = type;
  result.format = info.format;
  result.components = {
      VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
      VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
  result.subresourceRange = {imageAspectMask(info.format), 0,
                             singleMip ? 1u : info.mipLevels, 0,
                             info.arrayLayers};
  return result;
}
class RegularView final : public FONode<ImageView, fon_type::swap, RegularView>,
                          public MatImageViewBase {
public:
  RegularView(FramedEngine &engine, MatImage image, VkImageViewType type,
              bool singleMip)
      : FONode(engine, FOUses{&image->node()}),
        MatImageViewBase(fon_type::swap), m_image(std::move(image)),
        m_type(type), m_singleMip(singleMip) {}
  FOReconstructible &node() override { return *this; }
  VkImageView view(FrameID index) const override { return get(index); }
  VkImageView useView(const Frame &frame) override { return use(frame); }
  const VkImageViewCreateInfo &info() const override { return m_info; }
  void onUseAction(const Frame &, ImageView &) {}
  ImageView constructNew(FramedEngine &engine, FrameID index) {
    m_info = viewInfo(*m_image, index, m_type, m_singleMip);
    auto &device = engine.context().device();
    return ImageView(device, detail::checkedCreateImageView(
                                 device, m_info, vkw::HostAllocator::get(),
                                 device.core<1, 0>().vkCreateImageView));
  }

private:
  MatImage m_image;
  VkImageViewType m_type;
  bool m_singleMip;
  VkImageViewCreateInfo m_info{};
};
void intrusive_ptr_add_ref(RegularView *view) {
  intrusive_ptr_add_ref(static_cast<FONodeBase *>(view));
}
void intrusive_ptr_release(RegularView *view) {
  intrusive_ptr_release(static_cast<FONodeBase *>(view));
}
class PresentedView final
    : public FONode<ImageView, fon_type::ext, PresentedView>,
      public MatImageViewBase {
public:
  PresentedView(FramedEngine &engine, MatImage image, VkImageViewType type,
                bool singleMip)
      : FONode(engine, FOUses{&image->node()}), MatImageViewBase(fon_type::ext),
        m_image(std::move(image)), m_type(type), m_singleMip(singleMip) {}
  FOReconstructible &node() override { return *this; }
  VkImageView view(FrameID index) const override { return get(index); }
  VkImageView useView(const Frame &frame) override { return use(frame); }
  const VkImageViewCreateInfo &info() const override { return m_info; }
  unsigned getExtIndex(const Frame &frame) const {
    return static_cast<GraphicsEngine &>(frame.engine())
        .swapchain()
        .get()
        .currentImage();
  }
  void onUseAction(const Frame &, ImageView &) {}
  void constructNew(FramedEngine &engine,
                    boost::container::small_vector_base<ImageView> &objects) {
    auto &device = engine.context().device();
    auto images =
        static_cast<GraphicsEngine &>(engine).swapchain().get().images();
    for (uint32_t index = 0; index != images.size(); ++index) {
      m_info = viewInfo(*m_image, index, m_type, m_singleMip);
      objects.emplace_back(device,
                           detail::checkedCreateImageView(
                               device, m_info, vkw::HostAllocator::get(),
                               device.core<1, 0>().vkCreateImageView));
    }
  }

private:
  MatImage m_image;
  VkImageViewType m_type;
  bool m_singleMip;
  VkImageViewCreateInfo m_info{};
};
void intrusive_ptr_add_ref(PresentedView *view) {
  intrusive_ptr_add_ref(static_cast<FONodeBase *>(view));
}
void intrusive_ptr_release(PresentedView *view) {
  intrusive_ptr_release(static_cast<FONodeBase *>(view));
}
} // namespace
MatImage createImage(GraphicsEngine &engine, ImageSources sources,
                     const VkImageCreateInfo &info, bool presented,
                     MatAllocationTelemetry telemetry) {
  if (presented && !engine.swapchain())
    throw MaterializationError(MaterializationError::Code::unsupportedExecution,
                               "presentation requires a swapchain");
  if (presented)
    return engine.createNode<PresentedImage>(std::move(sources), info,
                                             std::move(telemetry));
  return engine.createNode<RegularImage>(std::move(sources), info,
                                         std::move(telemetry));
}
MatImageView createImageView(GraphicsEngine &engine, MatImage image,
                             VkImageViewType type, bool singleMip) {
  if (image->type() == fon_type::ext)
    return engine.createNode<PresentedView>(std::move(image), type, singleMip);
  return engine.createNode<RegularView>(std::move(image), type, singleMip);
}
} // namespace imvk::graph::vulkan_detail
