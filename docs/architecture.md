# Architecture and component boundaries

| Target | Responsibility | Public component dependencies |
| --- | --- | --- |
| imvk::base | Context, queues, frame resources, descriptors, shader stages and layouts | vkw, Boost |
| imvk::graphics | Graphics queue/frame execution and optional swapchain | base |
| imvk::copy | Owned one-time transfer workloads and completion | base |
| imvk::graph | Typed workflow IR, analyses, passes and Vulkan materialization | graphics |
| imvk::imvk | Aggregate SDK interface | all four components |

Standalone ComputeEngine is reserved/unavailable. Graph ComputePass uses the
GraphicsEngine-backed environment, including offscreen execution. SDK builds and
consumers do not need GLFW, GLM or Dear ImGui; those belong to the example app.

## Graph compilation and execution

A graph Context interns types and attributes. Workflow owns nodes; Values link
producers to operand Uses. Uses and results carry access, layout and constraint
metadata. Verification checks topology and node constraints before analysis.

```mermaid
flowchart LR
  S[Editable Workflow] --> C[CompiledWorkflow: owned copy]
  C --> P[Validated and lowered image plan]
  P --> M[MaterializationContext and borrowed environment]
  M --> R[Record jobs for a Frame]
  R --> Q[Engine submission and retirement]
```

CompiledWorkflow performs device-independent validation and transformation on an
owned copy. Format/type conversions, conversion fusion and image-chain splitting
can change that copy. The source remains editable. Logical format legality is
separate from device execution: the Vulkan backend checks actual format features
and dynamic image values before recording relevant operations.

MaterializationContext owns the plan and materialized handles/callbacks. It
records ordered jobs into an existing command recorder. ComputeContext and Scene
supply application-specific pipeline/dispatch/draw callbacks. Descriptor and
frame-resource wrappers retain their dependencies; retired payloads remain alive
through their submitted frame uses. See [lifetimes](lifetimes.md) and
[uploads](transfers.md) for the corresponding ownership and synchronization rules.

Normal library operation is quiet. Call `Workflow::dump(stream)` or
`MaterializationContext::dumpImageChains(stream)` for an explicit diagnostic dump.
Shader reflection failure propagates to the caller as `vkw::SPIRVReflectError`;
it is never logged and silently ignored.

## IR/backend split decision

The current graph target keeps its graphics dependency. This is a deliberate
retention decision for the present API rather than a claim that the IR is a
separate renderer-free library.

The boundary was checked against the actual CMake target graph and CPU binaries.
Graph exports graphics, which exports base; vkw/Boost remain in the public SDK
closure. There are 20 concrete node materialization implementations sharing node
vtables with attribute/IR behavior. Types also expose reflected descriptor and
Vulkan image metadata. A separate IR target therefore needs an explicit backend
visitor/dispatch boundary and a migration of these vtables/interfaces, rather
than a source-list-only split.

In the native MSVC configuration, the half-extents CPU regression executable has
only Windows/CRT DLL imports. All 81 CPU cases also passed with an intentionally
absent Vulkan ICD selected; no device or display is required to exercise the graph
compiler. Installed component consumers verify the real dependency closure.
These observations make the immediate runtime/testing benefit of an ABI-level
split small relative to that migration. They do not measure an alternative
implementation's compile-time or binary-size savings.

Future separation should be evaluated with compilation/include and submission
profiles, and should preserve an aggregate backend target with complete exports.
The current boundary remains supported while correctness and resource contracts
are established. No optimization or backend dispatch redesign is implied by this
decision.

`Stage::Description::shaders` requires successful reflection. Known linkage-only
fragments with unresolved imports can instead be listed in `unreflectedShaders`;
they still link, while layouts must come from reflected fragments or explicit
external sets. The example's general vertex/fragment modules use this explicit
policy. A malformed ordinary shader still throws `vkw::SPIRVReflectError`.
