# Using the supported backend

imvk requires C++23, vkw 0.0.4+, Boost 1.91 and pinned LLVM/MLIR 21.1.8.
The SDK has six static components: `utils` provides image helpers, `base` owns frame/submission resources,
`graphics` adds pipelines and optional presentation, `copy` submits transfers,
`graph_ir` compiles MLIR modules, and `graph` materializes them through Vulkan.
The aggregate target is `imvk::imvk`. Base-only consumers do not discover MLIR;
compiler-only consumers need no Vulkan runtime. See [tool setup](mlir.md).
A standalone compute engine is unavailable. Named `imvk.compute_pass` workloads
use the graphics/compute queue.

## A small compute graph

The complete executable regression is
[MlirComputeStorageWritesBecomeVisibleToSampledReads](../tests/gpu/ModuleRuntime.cpp).
Its [ImageKernel helper](../tests/gpu/GraphRuntime.hpp) creates reflected compute
stages, descriptors and pipelines. [ComputeShaders.hpp](../tests/gpu/ComputeShaders.hpp)
contains the GLSL and embedded SPIR-V, so this SDK test needs no specialized
shader compiler.

With an existing `RuntimeEnvironment environment{graphicsEngine}`, the
construction and ownership pattern is:

```cpp
namespace g = imvk::graph;
namespace ir = imvk::ir;
mlir::MLIRContext context;
ir::GraphBuilder source{context};
g::ComputeContext writer;
writer.descriptors.emplace_back(ir::storageImage(true));
writer.materialize = [](const auto &env, const auto &info) {
  return std::make_unique<imvk::test::ImageKernel>(
      env, info, imvk::test::writeComputeSpirv);
};
auto declaration = source.declareWorkload("compute.writer", g::computeContract(writer));
if (mlir::failed(declaration)) throw std::runtime_error("invalid declaration");
auto image = source.makeImage(source.extent({16, 8, 1}), source.format(VK_FORMAT_R32_UINT));
auto written = source.call(*declaration, image);
if (mlir::failed(written) || mlir::failed(source.setOutputs({{"result", written->front()}})))
  throw std::runtime_error("invalid graph");
g::WorkloadRegistry registry;
registry.setCompute("compute.writer", writer);
auto compiled = g::compile(source.module());
if (mlir::failed(compiled)) throw std::runtime_error("compilation failed");
auto execution = g::materializeGraph(environment, std::move(*compiled), registry);
```

This snippet names the test helpers above. The executable test supplies a second
sampled-image pass, records `execution->run(recorder, frame)`, waits with `flush`
and asserts the value 18 in every output word. For compute sampled descriptors,
pass `VK_SHADER_STAGE_COMPUTE_BIT` to `ir::sampledImage`; the plain contract's
stage mask is explicit. Scene/compute descriptions and factories are copied into
the registry. Keep the MLIR context alive through execution and keep borrowed
callback/environment state alive through submitted work. The editable source
module can be destroyed after compilation. Named output lookup uses
`execution->image("result")`.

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
swapchain or display. `imvk.render_pass` uses Vulkan 1.3 dynamic rendering:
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
Invalid module structure, missing callbacks, unsupported execution and invalid
dynamic values report structured `RuntimeError` codes. Compilation owns
a lowered clone and the runtime owns a factory snapshot. Callback captures
retain their explicit owned/borrowed lifetime contract. Frame handles and individual engines are confined to
one owner thread; sharing a Context does not add inter-queue device dependencies.

Native graph tests, Vulkan validation results, cross-linking and native Windows
interoperability are distinct evidence. CI records its own logs; Linux cross
builds do not establish Windows rendering support. [AGENTS.MD](../AGENTS.MD)
contains packaging commands; the ignored local migration ledger is not public
support documentation.
