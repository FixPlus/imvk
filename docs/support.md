# Using the supported backend

imvk requires C++23, vkw 0.0.4+ and Boost 1.91. The SDK has four static
components: `base` owns frame resources and submission infrastructure, `graphics`
adds graphics/compute pipelines and optional presentation, `copy` submits transfer
workloads, and `graph` compiles and executes workflows through graphics. The
aggregate target is `imvk::imvk`. A standalone compute engine is unavailable;
`graph::ComputePass` is supported on the graphics/compute queue.

## A small compute graph

The complete executable example is the GPU regression
[ComputeWritesAreVisibleToSampledReadsAcrossRepeatedRecompilation](../tests/gpu/Runtime.cpp).
Its [ImageKernel implementation](../tests/gpu/GraphRuntime.hpp) creates a reflected
compute stage and descriptors, binds a pipeline and dispatches once per pixel.
[ComputeShaders.hpp](../tests/gpu/ComputeShaders.hpp) includes the GLSL and embedded
SPIR-V, so this SDK test needs no specialized shader compiler.

The central graph construction is:

```cpp
namespace g = imvk::graph;
g::Context context;
g::ComputeContext writer;
writer.descriptors.emplace_back(g::DescriptorUseInfo::storageImage(true));
writer.materialization = [](const auto &environment, const auto &info) {
  return std::make_unique<imvk::test::ImageKernel>(
      environment, info, imvk::test::writeComputeSpirv);
};
g::Workflow workflow{context};
g::WorkflowBuilder builder{workflow, workflow.end()};
auto &source = imvk::test::makeImage(builder, 16, 8, 1);
auto &written = builder.create<g::ComputePass>(std::array{&source}, writer)
                    ->results().front();
// Add a consumer of written; the executable test reads every pixel back.
g::CompiledWorkflow compiled{workflow};
g::MaterializationContext execution{environment, std::move(compiled)};
```

This snippet uses the explicitly named test helpers above and an existing
`MaterializationEnvironment environment{graphicsEngine}`. The executable example
also supplies a second sampled-image compute pass, records `execution.run` inside
a frame submission, waits with `flush`, and asserts the exact value 18 in every
output pixel. Keep `context`, `writer`, environment and engine alive through
execution; shader/descriptor resources are owned by the materialized kernel.
The workflow may be edited or destroyed after compilation.

## Submission and resource ownership

[The installed SDK usage example](../nix/tests/consumer/usage.cpp) compiles both
owned graph execution and copy completion patterns. A copy future retains its
workload and waits even when discarded. The workload must retain its resource
owners; Context, device and allocator must outlive completion. Use `get()` when
you need to observe submission/completion errors. See [lifetimes](lifetimes.md)
and [graphics upload handoff](transfers.md) for shutdown and queue-family rules.

## Vulkan and image boundary

The exercised runtime baseline is Vulkan 1.3 with a graphics/compute/transfer
queue and an allocator compatible with vkw. Offscreen graphs need no surface,
swapchain or display. Graph `RenderPass` uses Vulkan 1.3 dynamic rendering:
enable `VkPhysicalDeviceVulkan13Features::dynamicRendering` when creating a
device for that path. Presentation additionally needs `VK_KHR_swapchain` and the
instance surface extensions required by the window system, plus a compatible
surface and presentation queue.
The validation tests additionally require `VK_LAYER_KHRONOS_validation` and
`VK_EXT_debug_utils`. Features/extensions required by application shaders or
rendering must be enabled by the application when creating its device; imvk does
not enable arbitrary shader features on its behalf.

Graph allocations support complete single-sample 1D/2D/3D images, 1D/2D arrays,
all declared mip levels, uncompressed single-plane color and pure depth formats.
Stencil, combined depth/stencil, compressed, multiplane, cube, sparse, protected
and unknown formats/flags are rejected. Hardware format/tiling usage support
still applies. Copies require matching shape/format/mips/layers. Resizes and
conversions use nearest-filter blits; numeric signedness/depth compatibility and
source/destination format features are checked before recording. This is not a
promise that every allowed format supports every operation on every device.

Dynamic image attributes must produce valid values before lazy resource use.
Invalid workflow structure, missing callbacks, unsupported execution and invalid
dynamic values report structured `MaterializationError` codes. Compilation owns
a lowered plan; borrowed Scene/ComputeContext objects and their captured state
remain application-owned. Frame handles and individual engines are confined to
one owner thread; sharing a Context does not add inter-queue device dependencies.

Native graph tests, Vulkan validation results, cross-linking and native Windows
interoperability are distinct evidence. CI records its own logs; Linux cross
builds do not establish Windows rendering support. [AGENTS.MD](../AGENTS.MD)
contains packaging commands; the ignored local migration ledger is not public
support documentation.
