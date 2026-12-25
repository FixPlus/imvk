# Architecture and component boundaries

| Target | Responsibility | Public component dependencies |
| --- | --- | --- |
| imvk::base | Device context, queues, frame resources, descriptors, shader stages and layouts | vkw, Boost |
| imvk::graphics | Graphics/compute execution and optional swapchain | base |
| imvk::copy | Owned transfer workloads and completion | base |
| imvk::graph_ir | Registered MLIR dialect, builders, metadata, transforms and compilation | selected LLVM/MLIR libraries |
| imvk::graph | Vulkan materialization and named workload registry | graph_ir, graphics |
| imvk::imvk | Aggregate SDK interface | all five components |

`graph_ir` has no vkw, Boost or graphics runtime link dependency. Its private
format utilities use Vulkan headers. Base/graphics/copy consumers discover their
own exported closure without finding LLVM/MLIR. Compiler-only consumers request
`find_package(imvk COMPONENTS graph_ir CONFIG REQUIRED)`. SDK consumers need no
GLFW, GLM or Dear ImGui; those belong to the example application.

Standalone `ComputeEngine` remains unavailable. Named `imvk.compute_pass`
workloads execute through the graphics/compute queue, including offscreen use.

## Graph compilation and execution

The editable source is an ordinary MLIR module. `ir::GraphBuilder` constructs
registered operations and opaque workload declarations; image extents carry
independent vector components and an explicit dimensional kind. Callback objects,
application pointers and Vulkan handles live in `WorkloadRegistry`, outside IR.
The supported source/configuration is pinned in [MLIR integration](mlir.md).

```mermaid
flowchart LR
  S[Editable MLIR module] --> C[CompiledModule: owned clone]
  C --> P[Metadata, conversions, storage and barriers]
  P --> M[MaterializationContext and factory snapshot]
  M --> R[Ordered Vulkan recording jobs]
  R --> Q[Engine submission and frame retirement]
```

`compile` validates and clones the selected entry. Its pipeline repairs image
contracts, lowers supported host arithmetic, preserves logical image versions,
assigns physical storage and plans synchronization. Named entry returns retain
exported versions. Planned input is verified rather than rewritten; stale plans
are errors. Compiled operations must remain frozen. No custom Node/Use/Value/Type
compiler hierarchy, importer or alternate workflow compiler remains.

The Vulkan backend dispatches directly over registered operations. It snapshots
all reachable named factories and checks complete contracts before resources are
created. Checked host expressions run in block order on each frame; image/device
limits, copy/blit support and actual swapchain metadata are checked before use.
Factories run lazily after their required metadata, resources and views exist.
Jobs retain copied descriptions and runtime handles, never editable IR pointers.

`Scene` and `ComputeContext` describe bindings with the same plain
`ir::AttachmentContract` and `ir::DescriptorContract` used by declarations. Their
factories produce draw/dispatch callbacks. Command factories extend recording
through an existing buffer recorder and declared image access contracts. Use
named outputs through `MaterializationContext::image("name")`; explicit value
lookup accepts only the final module's values. See [lifetimes](lifetimes.md) and
[uploads](transfers.md) for shutdown and queue-family rules.

The editor stores disconnected pins in `ir::editor::GraphDraft`, outside
executable IR. Stable editor IDs and MLIR locations map diagnostics back to nodes.
Commit orders a valid graph while preserving effects; failed edits retain the
latest working runtime. A replacement becomes active after successful recording,
and submitted resources remain owned until frame retirement.

Normal library operation is quiet. Print `CompiledModule::module()` for IR or
call `MaterializationContext::dumpResourcePlan(stream)` for an explicit compiled
module/resource-plan dump. Shader reflection errors propagate to the caller as
`vkw::SPIRVReflectError`. Known linkage-only fragments can be listed explicitly in
`unreflectedShaders`; they still link, while layouts come from reflected
fragments or external sets. Malformed ordinary shaders remain errors.
