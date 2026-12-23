#include "imvk/graph/Materialization.hpp"
#include "imvk/graph/ImageSupport.hpp"
#include "imvk/graph/Nodes.hpp"
#include "imvk/graph/Passes.hpp"
#include "imvk/graph/detail/ImageView.hpp"
#include <ostream>
#if defined(IMVK_HAS_MLIR_COMPILER)
#include "Vulkan/Runtime.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"
#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
#include <mlir/IR/Diagnostics.h>
#endif
namespace imvk::graph {

VkImageType imageTypeForExtents(VkExtent3D extents) {
  if (extents.depth > 1)
    return VK_IMAGE_TYPE_3D;
  if (extents.height > 1)
    return VK_IMAGE_TYPE_2D;
  return VK_IMAGE_TYPE_1D;
}

VkImageViewType imageViewTypeForImage(const VkImageCreateInfo &info) {
  switch (info.imageType) {
  case VK_IMAGE_TYPE_1D:
    return info.arrayLayers > 1 ? VK_IMAGE_VIEW_TYPE_1D_ARRAY
                                : VK_IMAGE_VIEW_TYPE_1D;
  case VK_IMAGE_TYPE_2D:
    return info.arrayLayers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                : VK_IMAGE_VIEW_TYPE_2D;
  case VK_IMAGE_TYPE_3D:
    return VK_IMAGE_VIEW_TYPE_3D;
  default:
    return VK_IMAGE_VIEW_TYPE_MAX_ENUM;
  }
}

std::optional<VkImageType> imageTypeForViewType(VkImageViewType viewType) {
  switch (viewType) {
  case VK_IMAGE_VIEW_TYPE_1D:
  case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
    return VK_IMAGE_TYPE_1D;
  case VK_IMAGE_VIEW_TYPE_2D:
  case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
    return VK_IMAGE_TYPE_2D;
  case VK_IMAGE_VIEW_TYPE_3D:
    return VK_IMAGE_TYPE_3D;
  default:
    return std::nullopt;
  }
}

bool imageViewTypeAcceptsLayers(VkImageViewType viewType, size_t layers) {
  switch (viewType) {
  case VK_IMAGE_VIEW_TYPE_1D:
  case VK_IMAGE_VIEW_TYPE_2D:
  case VK_IMAGE_VIEW_TYPE_3D:
    return layers == 1;
  case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
  case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
    return layers > 1;
  default:
    return false;
  }
}

class RegularImageView {
public:
  RegularImageView(const vkw::Device &device, VkImageView view)
      : m_imageView(view, ViewDestructor{device}) {}

  operator VkImageView() const noexcept { return m_imageView.get(); }

private:
  struct ViewDestructor {
    vkw::StrongReference<vkw::Device const> device;
    void operator()(VkImageView view) {
      if (!view)
        return;
      device.get().core<1, 0>().vkDestroyImageView(device.get(), view,
                                                   vkw::HostAllocator::get());
    }
  };
  std::unique_ptr<VkImageView_T, ViewDestructor> m_imageView;
};

static void completeImageViewInfo(VkImageViewCreateInfo &info,
                                  MatImageBase &image, FrameID id) {
  auto &imgInfo = image.info();
  info.image = image.image(id);
  info.viewType = imageViewTypeForImage(imgInfo);
  info.format = imgInfo.format;
  info.subresourceRange.layerCount = imgInfo.arrayLayers;
  info.subresourceRange.levelCount = imgInfo.mipLevels;
  info.subresourceRange.aspectMask = imageAspectMask(imgInfo.format);
}
class RegularImageViewNode final
    : public FONode<RegularImageView, fon_type::swap, RegularImageViewNode>,
      public MatImageViewBase {
public:
  using Base = FONode<RegularImageView, fon_type::swap, RegularImageViewNode>;
  RegularImageViewNode(FramedEngine &engine, const MatImage &image,
                       const VkImageViewCreateInfo &info)
      : Base(engine, FOUses{&image->node()}), MatImageViewBase(fon_type::swap),
        m_info(info) {
    assert(image->type() == fon_type::swap);
  }
  FOReconstructible &node() final { return *this; }
  VkImageView view(FrameID id) const final { return get(id); }
  VkImageView useView(const Frame &id) final { return use(id); }
  const VkImageViewCreateInfo &info() const final {
    assert(!isDestroyed());
    return m_info;
  }

  void onUseAction(const Frame &frame, RegularImageView &obj) {
    // do nothing
  }
  RegularImageView constructNew(FramedEngine &engine, FrameID frame) {
    VkImageViewCreateInfo infoCopy = m_info;
    auto *img = dynamic_cast<MatImageBase *>(&getUseRaw(0));
    assert(img);
    completeImageViewInfo(infoCopy, *img, frame);
    auto &device = engine.context().device();
    auto ret = detail::checkedCreateImageView(
        device, infoCopy, vkw::HostAllocator::get(),
        device.core<1, 0>().vkCreateImageView);
    return RegularImageView(device, ret);
  }
  VkImageViewCreateInfo m_info{};
};

inline void intrusive_ptr_add_ref(RegularImageViewNode *p) {
  assert(p);
  intrusive_ptr_add_ref(static_cast<FONodeBase *>(p));
}
inline void intrusive_ptr_release(RegularImageViewNode *p) {
  assert(p);
  intrusive_ptr_release(static_cast<FONodeBase *>(p));
}

class SwapchainImageViewNode final
    : public FONode<RegularImageView, fon_type::ext, SwapchainImageViewNode>,
      public MatImageViewBase {
public:
  using Base = FONode<RegularImageView, fon_type::ext, SwapchainImageViewNode>;
  SwapchainImageViewNode(FramedEngine &engine, const MatImage &image,
                         const VkImageViewCreateInfo &info)
      : Base(engine, FOUses{&image->node()}), MatImageViewBase(fon_type::ext),
        m_info(info) {
    assert(image->type() == fon_type::ext);
  }
  FOReconstructible &node() final { return *this; }
  VkImageView view(FrameID id) const final { return get(id); }
  VkImageView useView(const Frame &id) final { return use(id); }
  const VkImageViewCreateInfo &info() const final {
    assert(!isDestroyed());
    return m_info;
  }

  unsigned getExtIndex(const Frame &frame) const {
    return static_cast<GraphicsEngine &>(frame.engine())
        .swapchain()
        .get()
        .currentImage();
  }
  void onUseAction(const Frame &frame, RegularImageView &obj) {
    // do nothing
  }
  void
  constructNew(FramedEngine &engine,
               boost::container::small_vector_base<RegularImageView> &res) {
    auto &swap = static_cast<GraphicsEngine &>(engine).swapchain().get();
    auto images = swap.images();
    auto *img = dynamic_cast<MatImageBase *>(&getUseRaw(0));
    assert(img);
    auto &parent = *img;
    std::ranges::transform(
        std::ranges::iota_view{0ul, std::ranges::size(images)},
        std::back_inserter(res), [&](auto index) {
          VkImageViewCreateInfo infoCopy = m_info;
          completeImageViewInfo(infoCopy, *img, index);
          auto &device = engine.context().device();
          auto ret = detail::checkedCreateImageView(
              device, infoCopy, vkw::HostAllocator::get(),
              device.core<1, 0>().vkCreateImageView);
          return RegularImageView(device, ret);
        });
  }
  VkImageViewCreateInfo m_info;
};

inline void intrusive_ptr_add_ref(SwapchainImageViewNode *p) {
  assert(p);
  intrusive_ptr_add_ref(static_cast<FONodeBase *>(p));
}
inline void intrusive_ptr_release(SwapchainImageViewNode *p) {
  assert(p);
  intrusive_ptr_release(static_cast<FONodeBase *>(p));
}

static MatImageView createImageView(const MaterializationContext &ctx,
                                    const MatImage &image,
                                    const VkImageViewCreateInfo &info) {
  switch (image->type()) {
  case fon_type::swap:
    return ctx.env().engine().createNode<RegularImageViewNode>(image, info);
  case fon_type::ext:
    return ctx.env().engine().createNode<SwapchainImageViewNode>(image, info);
  default:
    assert(0 && "unsupported");
    return nullptr;
  }
}

namespace {
struct OrderCompare {
  const Workflow *pwf;
  OrderCompare(Workflow &wf) : pwf(&wf) {}
  bool operator()(const Node &a, const Node &b) const {
    return std::distance(pwf->begin(), pwf->iteratorTo(&a)) <
           std::distance(pwf->begin(), pwf->iteratorTo(&b));
  }
  bool operator()(const Use &a, const Use &b) const {
    return std::invoke(*this, a.user(), b.user());
  }
  bool operator()(const Use *a, const Use *b) const {
    return std::invoke(*this, a->user(), b->user());
  }
};

} // namespace

static const ImageDefInfo &imageDef(const Value &v) {
  return static_cast<const ImageDefInfo &>(v.info());
}

static const ImageUseInfo &imageUse(const Use &v) {
  return static_cast<const ImageUseInfo &>(*v.info());
}

static void fillInInfo(ImageValueChain &chain, const AttributesAnalysis &aa) {
  auto &imageInfo = chain.imageInfo;
  auto &definingOp = *chain.chain.front().def;
  auto &definingAttrs = aa.getAttributesFor<Attributes<ImageTy>>(definingOp);
  auto &defInfo = imageDef(definingOp);

  VkImageViewCreateInfo commonView{};
  commonView.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  commonView.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
  commonView.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
  commonView.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
  commonView.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
  commonView.viewType = VK_IMAGE_VIEW_TYPE_MAX_ENUM;

  imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  imageInfo.pNext = nullptr;
  imageInfo.flags = 0;
  imageInfo.imageType = VK_IMAGE_TYPE_MAX_ENUM;
  if (auto format = definingAttrs.format.getConstant())
    imageInfo.format = *format;
  if (auto extents = definingAttrs.extents.getConstant())
    imageInfo.extent = *extents;
  if (auto imageType = definingAttrs.imageType.getConstant())
    imageInfo.imageType = *imageType;
  if (auto levels = definingAttrs.levels.getConstant())
    imageInfo.mipLevels = *levels;
  if (auto layers = definingAttrs.layers.getConstant())
    imageInfo.arrayLayers = *layers;
  imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
  imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
  imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; // defInfo.access.layout;
  commonView.viewType = imageViewTypeForImage(imageInfo);

  for (auto &binding : chain.chain) {
    const ImageDefInfo &def = imageDef(*binding.def);
    for (auto &use : binding.def->users()) {
      const ImageUseInfo &info = imageUse(use);
      imageInfo.usage |= info.access.usage;
    }
    imageInfo.usage |= def.access.usage;
    binding.viewInfo = commonView;
  }
}

static bool isPresented(const ImageValueChain &chain) {
  return std::ranges::any_of(chain.chain, [](const auto &binding) {
    return std::ranges::any_of(binding.def->users(), [](const auto &use) {
      return isa<Present>(&use.user());
    });
  });
}

std::vector<ImageValueChain> materializeImageValueChains(Workflow &wf) {
  auto aa = AttributesAnalysis{wf};
  std::unordered_set<Value *> visited;
  std::vector<ImageValueChain> chains;
  auto isImage = [](Value &val) { return isa<ImageTy>(&val.type()); };
  auto nonPassthrough = [](Value &val) { return !imageDef(val).passthrough; };
  auto nonEmptyUse = [](Use &use) { return !imageUse(use).access.empty(); };
  auto processValue = [&](Value &val, ImageValueChain &chain) -> Value * {
    boost::container::small_vector<Use *, 4> uses;
    std::ranges::transform(val.users() | std::views::filter(nonEmptyUse),
                           std::back_inserter(uses),
                           [](auto &use) { return &use; });
    auto orderUses = [&wf](const Use *a, const Use *b) {
      if (&a->user() == &b->user()) {
        return imageUse(*a).passthrough && !imageUse(*b).passthrough;
      } else
        return OrderCompare{wf}(a, b);
    };
    std::sort(uses.begin(), uses.end(), orderUses);

    size_t lastBoundUse = uses.size();

    for (size_t useIndex = uses.size(); useIndex-- > 0;) {
      auto &use = uses[useIndex];
      auto &useInfo = imageUse(*use);
      if (!useInfo.passthrough)
        continue;
      if (useIndex + 1 == lastBoundUse)
        continue;
      // create a copy of object just before this use and relink further uses to
      // new copy.
      WorkflowBuilder bldr{wf, use->user()};
      Node *cloneImage = bldr.create<Clone<ImageTy>>(val);
      auto &cloneImageVal = cloneImage->results().front();
      // We don't need a copy if source image is undefined.
      bool needCopyNode =
          !isa<MakeImage>(&val.node()) && !isa<Clone<ImageTy>>(&val.node());
      Node *copyImage = needCopyNode
                            ? bldr.create<Copy<ImageTy>>(val, cloneImageVal)
                            : cloneImage;
      auto &copyImageVal =
          needCopyNode ? copyImage->results().front() : cloneImageVal;
      aa.insertValue(&copyImageVal, &aa.getAttributesFor(val));
      aa.insertValue(&cloneImageVal, &aa.getAttributesFor(val));
      Use *copyUse = &copyImage->uses().front();
      for (Use *u : std::span<Use *>{uses}.subspan(
               useIndex + 1, lastBoundUse - useIndex - 1)) {
        u->replaceBy(&copyImageVal);
      }
      const auto nextUse = useIndex + 1;
      uses[nextUse] = copyUse;
      std::swap(use, uses[nextUse]);
      lastBoundUse = nextUse + 1;
    }

    uses.resize(lastBoundUse);

    Value *currentValue = &val;
    chain.chain.emplace_back(currentValue);

    if (uses.empty())
      return nullptr;

    // Insert barriers to add def -> use dependency and handle layout transits.
    const ImageDefInfo *currentDefInfo = &imageDef(*currentValue);

    for (auto useIt = uses.begin(); useIt != uses.end(); ++useIt) {
      auto *useInfo = &imageUse(**useIt);
      if (useInfo->access.empty())
        continue;
      auto defLayout = currentDefInfo->access.layout;
      auto useLayout = useInfo->access.layout;
      // Don't need a barrier if layouts out use and def scopes are the same
      // unless: def scope has non-null access or use is passthrough in which
      // case it has extended access scope and always requires a barrier.
      if (currentDefInfo->access.accessFlags == 0 && !useInfo->passthrough &&
          defLayout == useLayout)
        continue;
      WorkflowBuilder bldr{wf, (*useIt)->user()};
      auto *attrs = &aa.getAttributesFor(*currentValue);
      currentValue =
          &bldr.create<Barrier<ImageTy>>(*currentValue, defLayout, useLayout)
               ->results()
               .front();
      aa.insertValue(currentValue, attrs);
      currentDefInfo = static_cast<const ImageDefInfo *>(&currentValue->info());
      chain.chain.emplace_back(currentValue);
      for (auto &u : std::ranges::subrange(useIt, std::end(uses))) {
        u->replaceBy(currentValue);
      }
    }
    auto *lastUse = uses.back();
    auto *lastUseInfo = static_cast<const ImageUseInfo *>(lastUse->info());
    if (auto nextIndex = lastUseInfo->passthrough) {
      return &lastUse->user().results()[*nextIndex];
    }
    return nullptr;
  };

  for (auto &&node : wf) {
    for (auto &&val : node.results() | std::views::filter([&](auto &v) {
                        return isImage(v) && nonPassthrough(v);
                      })) {
      auto &nextChain = chains.emplace_back();
      auto *currentValue = &val;
      while (currentValue = processValue(*currentValue, nextChain))
        ;
      nextChain.presented = isPresented(nextChain);
      fillInInfo(nextChain, aa);
    }
  }
  return chains;
}

bool MaterializationContext::startsImageChain(Value &val) {
  return m_chains.contains(&val);
}
bool MaterializationContext::isPresentedImageChain(Value &val) {
  assert(m_chains.contains(&val));
  return m_chains.at(&val).presented;
}
const VkImageCreateInfo &
MaterializationContext::chainImageTemplate(Value &val) {
  assert(m_chains.contains(&val));
  return m_chains.at(&val).imageInfo;
}

void MaterializationContext::materializeImageChain(Value &val,
                                                   const MatImage &image) {
  assert(m_chains.contains(&val));
  auto &chain = m_chains.at(&val);
  assert(!chain.chain.empty());
  auto viewInfo = chain.chain.front().viewInfo;
  MatImageView view;
  constexpr VkImageUsageFlags viewUsage =
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
  if (chain.imageInfo.usage & viewUsage)
    view = createImageView(*this, image, viewInfo);
  for (auto &&c : chain.chain) {
    std::get<MatMap<MatImage>>(m_mats)[c.def] = image;
    if (view)
      std::get<MatMap<MatImageView>>(m_mats)[c.def] = view;
  }
}
void MaterializationContext::materializeNode(Node &n, MatNode &&action) {
  m_nodes[&n] = std::move(action);
}

std::vector<ImageValueChain> prepareWorkflowForMaterialization(Workflow &wf) {
  auto validate = [&] {
    if (auto error = verifyWorkflow(wf))
      throw MaterializationError(MaterializationError::Code::invalidWorkflow,
                                 std::string(error->error->what()));
  };
  validate();
  try {
    InsertFormatConversionsPass{}.run(wf);
    InsertImageTypeConversionsPass{}.run(wf);
    CombineImageConversionsPass{}.run(wf);
    RemoveAssumeCompatibleFormatsPass{}.run(wf);
    RemoveAssumeCompatibleExtentsPass{}.run(wf);
#ifndef NDEBUG
    validate();
#endif
    auto chains = materializeImageValueChains(wf);
#ifndef NDEBUG
    validate();
#endif
    return chains;
  } catch (const MaterializationError &) {
    throw;
  } catch (const std::exception &error) {
    throw MaterializationError(MaterializationError::Code::unsupportedExecution,
                               error.what());
  }
}

namespace {
Workflow validatedCompilationCopy(const Workflow &source) {
  if (auto error = verifyWorkflow(source))
    throw MaterializationError(MaterializationError::Code::invalidWorkflow,
                               std::string(error->error->what()));
  return Workflow{source};
}
} // namespace

CompiledWorkflow::CompiledWorkflow(const Workflow &source)
    : m_workflow(validatedCompilationCopy(source)),
      m_chains(prepareWorkflowForMaterialization(m_workflow)) {}

MaterializationContext::MaterializationContext(
    const MaterializationEnvironment &env, const Workflow &source)
    : MaterializationContext(env, CompiledWorkflow{source}) {}

MaterializationContext::MaterializationContext(
    const MaterializationEnvironment &env, CompiledWorkflow &&compiled)
    : m_compiled(std::move(compiled)), m_env(env) {
  auto &wf = m_compiled->m_workflow;
  {
    auto imageChains = std::move(m_compiled->m_chains);
    for (auto &chain : imageChains) {
      if (chain.presented && !env.engine().swapchain())
        throw MaterializationError(
            MaterializationError::Code::unsupportedExecution,
            "present requires a swapchain");
      assert(!chain.chain.empty());
      auto *def = chain.chain.front().def;
      m_chains[def] = std::move(chain);
    }
    imageChains.clear();
  }
  for (auto &&n : wf) {
    if (!n.materialize(*this))
      throw MaterializationError(
          MaterializationError::Code::unsupportedExecution,
          "unsupported materialization for node " + std::string(n.name()));
  }
  for (auto &&n : wf) {
    if (m_nodes.contains(&n)) {
      m_submissions.emplace_back(&m_nodes.at(&n));
    }
  }
}

void MaterializationContext::dumpImageChains(std::ostream &os) const {
#if defined(IMVK_HAS_MLIR_COMPILER)
  if (m_moduleRuntime)
    return m_moduleRuntime->dump(os);
#endif
  for (const auto &node : m_compiled->workflow()) {
    for (const auto &result : node.results()) {
      auto found = m_chains.find(const_cast<Value *>(&result));
      if (found == m_chains.end())
        continue;
      for (const auto &binding : found->second.chain)
        os << *binding.def << " -> ";
      os << "null\n";
    }
  }
}

MaterializationContext::~MaterializationContext() = default;
MaterializationContext::MaterializationContext(
    MaterializationContext &&) noexcept = default;
void MaterializationContext::run(vkw::BufferRecorder &recorder,
                                 const Frame &frame) {
#if defined(IMVK_HAS_MLIR_COMPILER)
  if (m_moduleRuntime)
    return m_moduleRuntime->run(recorder, frame);
#endif
  for (auto *submission : m_submissions)
    std::invoke(*submission, recorder, frame);
}
#if defined(IMVK_HAS_MLIR_COMPILER)
namespace {
CompiledModule compileOrThrow(mlir::ModuleOp source,
                              const CompileOptions &options) {
  if (!source)
    throw MaterializationError(MaterializationError::Code::invalidWorkflow,
                               "graph source module must not be null");
  std::string diagnostics;
  mlir::ScopedDiagnosticHandler handler(
      source.getContext(), [&](mlir::Diagnostic &diagnostic) {
        llvm::raw_string_ostream stream(diagnostics);
        diagnostic.print(stream);
        stream << '\n';
        return mlir::success();
      });
  auto compiled = compile(source, options);
  if (mlir::failed(compiled))
    throw MaterializationError(MaterializationError::Code::invalidWorkflow,
                               diagnostics);
  return std::move(*compiled);
}
} // namespace
MaterializationContext::MaterializationContext(
    const MaterializationEnvironment &env, mlir::ModuleOp source,
    const WorkloadRegistry &registry, const CompileOptions &options)
    : MaterializationContext(env, compileOrThrow(source, options), registry) {}
MaterializationContext::MaterializationContext(
    const MaterializationEnvironment &env, CompiledModule &&compiled,
    const WorkloadRegistry &registry)
    : m_env(env), m_moduleRuntime(std::make_unique<vulkan_detail::Runtime>(
                      env, std::move(compiled), registry)) {}
const CompiledModule &MaterializationContext::compiledModule() const {
  if (!m_moduleRuntime)
    throw std::logic_error("this materialization owns a legacy workflow");
  return m_moduleRuntime->compiled();
}
const MatImage &MaterializationContext::image(llvm::StringRef name) const {
  if (!m_moduleRuntime)
    throw std::logic_error("named image exports require an MLIR module");
  return m_moduleRuntime->image(name);
}
const MatImage &MaterializationContext::image(mlir::Value value) const {
  if (!m_moduleRuntime)
    throw std::logic_error(
        "compiled-value image lookup requires an MLIR module");
  return m_moduleRuntime->image(value);
}
MatImageView MaterializationContext::imageView(llvm::StringRef name) const {
  if (!m_moduleRuntime)
    throw std::logic_error("named image views require an MLIR module");
  return m_moduleRuntime->view(name);
}
#endif

} // namespace imvk::graph
