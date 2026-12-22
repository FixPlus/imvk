# MLIR graph compiler

The graph migration is opt-in with `IMVK_BUILD_MLIR_COMPILER=ON`. It currently
provides the registered `imvk` dialect, metadata/version interfaces, verification,
folding, and `imvk-opt`. Vulkan execution still uses the legacy workflow backend
while the remaining compiler and materializer stages are ported.

## Dependencies and builds

Use LLVM/MLIR **21.1.8**, source revision
`2078da43e25a4623cab2d0d60decddf709aaea28` (`llvmorg-21.1.8`), with RTTI enabled
and LLVM exceptions disabled. imvk retains exception handling. Exceptions must
be caught before returning through LLVM/MLIR callbacks. Use matching native
`mlir-tblgen` and `llvm-tblgen` executables, also when compiling target libraries
for Windows. MSVC Release libraries use `/MD`; Debug libraries use `/MDd`.

The locked Nix package exposes the experimental compiler separately:

```sh
nix build .#imvk-mlir .#checks.x86_64-linux.mlir-ir -L
nix build .#checks.x86_64-linux.installed-mlir-consumer -L
```

With installed dependencies and offline test tools:

```sh
cmake --preset sdk-release -DIMVK_BUILD_MLIR_COMPILER=ON \
  -DLLVM_DIR=/prefix/lib/cmake/llvm -DMLIR_DIR=/prefix/lib/cmake/mlir \
  -DLLVM_TABLEGEN_EXE=/host/bin/llvm-tblgen \
  -DMLIR_TABLEGEN_EXE=/host/bin/mlir-tblgen \
  -DIMVK_FILECHECK_EXECUTABLE=/host/bin/FileCheck \
  -DIMVK_LIT_SOURCE_DIR=/llvm-source/llvm/utils/lit
cmake --build --preset sdk-release
ctest --preset sdk-release
```

An installed `lit`/`llvm-lit` executable can replace `IMVK_LIT_SOURCE_DIR`.
Configuration and tests never download dependencies. On localized Windows
systems, use a UTF-8 console (`chcp 65001`) before the initial CMake configure
so Ninja recognizes MSVC's include prefix and tracks generated-header changes.
Reconfigure in a fresh directory if the prefix was previously misdetected.

`imvk::graph_ir` has no vkw/graphics/Boost link dependency. Installed compiler-only
clients use `find_package(imvk COMPONENTS graph_ir CONFIG REQUIRED)` and link
`imvk::graph_ir`; LLVM/MLIR must be discoverable. Enable C and CXX in the consumer
project for LLVM's configuration probes. Base-only clients use
`find_package(imvk COMPONENTS base CONFIG REQUIRED)` and need no LLVM/MLIR.

## IR conventions

Text modules use `imvk.ir_version = 1 : i32`. `imvk.entry` marks a defined,
single-block `func.func` with no arguments. Image results require unique,
nonempty `imvk.export_name` result attributes. The context must outlive every
module and clone. A clone owns its operations, not its borrowed MLIR context.

`!imvk.image` describes a logical image version; `!imvk.format` describes a
runtime-capable format value. Counts are unsigned interpretations of signless
`i64`; validate before narrowing to Vulkan's 32-bit counts. Extents are
`vector<3xi32>` with unsigned components. Their separate `i32` kind is 1, 2, or 3.
Half-extent operations transform components and preserve the paired kind value.

`#imvk.format<N>` uses the stable Vulkan format number: 37 is
`VK_FORMAT_R8G8B8A8_UNORM`, 126 is `VK_FORMAT_D32_SFLOAT`. The supported set is
uncompressed single-plane color or pure depth; stencil is unsupported. Channel
constraints are ordered R/G/B/A/D/S. A bit width of -1 is unspecified; zero
requires absence, including when a numeric-format constraint is present.
`#imvk.view<any>` leaves view dimensionality unconstrained; its sentinel is a
compiler contract value, not a Vulkan image-view enumeration.

```mlir
module attributes {imvk.ir_version = 1 : i32} {
  func.func @frame() -> (!imvk.image {imvk.export_name = "color"})
      attributes {imvk.entry} {
    %extent = arith.constant dense<[16, 1, 1]> : vector<3xi32>
    %kind = arith.constant 3 : i32
    %one = arith.constant 1 : i64
    %format = imvk.format_constant #imvk.format<37>
    %image = imvk.make_image %extent, %format, %one, %one, %kind
        : (vector<3xi32>, !imvk.format, i64, i64, i32) -> !imvk.image
    return %image : !imvk.image
  }
}
```

`clone_image` creates fresh matching storage with undefined contents;
`copy_image` copies into an explicit destination and updates operand 1.
Allocations and runtime/command operations carry conservative effects to retain
freshness, observable calls and source order. Metadata queries and scalar
operations can fold. `imvk-opt --canonicalize --cse` exercises these rules;
resource planning must precede execution, and generic optimization must not run
after a frozen physical plan without recomputing that plan.

The initial persistence contract is versioned text. MLIR's bytecode container
does not establish compatibility of future imvk dialect semantics.

## Builders and named workloads

`imvk/graph/IR/Builders.hpp` provides `imvk::ir::GraphBuilder`, an owning module
builder backed directly by MLIR operations. `ExtentValue` pairs components with
their independent image-kind SSA value. `takeModule()` transfers operation
ownership while retaining the caller's context lifetime requirement.

```cpp
mlir::MLIRContext context;
imvk::ir::GraphBuilder graph(context);
imvk::ir::WorkloadContract contract{
    imvk::ir::WorkloadKind::compute, std::nullopt,
    {imvk::ir::storageImage(true)}, {0}};
auto declaration = graph.declareWorkload("compute.writer", contract);
if (mlir::failed(declaration))
  return;
auto image = graph.makeImage(graph.extent({16, 16, 1}), graph.format(37));
auto results = graph.call(*declaration, image);
if (mlir::failed(results) ||
    mlir::failed(graph.setOutputs({{"color", results->front()}})))
  return;
auto module = graph.takeModule();
```

Bodyless `imvk.extern` declarations carry the full resource contract. Host,
render, compute and command calls reference them through MLIR symbol attributes.
Result mappings name updated operand positions, including sparse descriptor
positions. Repeated read-only operands are allowed; writable aliases of the same
logical value are rejected. Host calls remain ordered runtime sources.

`imvk/graph/Workloads.hpp` supplies the runtime `WorkloadRegistry`. Its records
own context-independent contract descriptions and callback objects. `setScene`
and `setCompute` adapt existing factories; command factories provide an explicit
extension path. `snapshot(entry)` resolves and validates every referenced
factory before invocation or resource creation. A snapshot retains immutable
records across registry replacement and destruction of the source MLIR context.
Shared callback captures remain owned; borrowed captures keep their usual caller
lifetime. A command callback's span is call-local.

During migration, `LegacyImport.hpp` translates a `Workflow` into an owned MLIR
module. Supply explicit scene, compute and dynamic-source name tables through
`LegacyImportOptions`. The importer neither invokes nor requires runtime
factories. It retains no legacy graph pointers, and unknown custom nodes require
explicit adapters that emit registered MLIR operations. This is a temporary
one-way API; no MLIR-to-Workflow execution path is provided.

## Metadata and conversion passes

`ImageMetadataAnalysis` records each image's extent, kind, format, layer count
and mip count independently, as constant, symbolic SSA expression or unknown.
It is an ordinary MLIR analysis and must be recomputed after structural changes.
Unknown metadata is independent of undefined pixel contents.

The compiler-only target registers these `imvk-opt` passes:

- `imvk-insert-format-conversions` chooses deterministic shared blit targets.
- `imvk-insert-image-kind-conversions` resolves view kinds and checks array layers.
- `imvk-combine-image-conversions` folds undefined fresh storage and fuses both
  conversion orders while retaining shared consumers and explicit kind guards.
- `imvk-resolve-assumptions` removes compatibility markers after repair.
- `imvk-lower-half-extent` folds static extents or emits unsigned vector
  `arith.divui` and `arith.maxui` while preserving the independent kind value.

Run the passes in that order. They require logical input and reject frozen
storage annotations. They do not invoke callbacks or require a Vulkan device.
Storage planning, synchronization and device validation are subsequent stages;
conversion output alone is not an executable runtime plan.

## Storage and synchronization plans

`imvk-compile` runs the conversion passes, storage planning, barrier planning and
final materializability verification. The resulting entry has
`imvk.plan_stage = "materializable"` and `imvk.planned_version = 1 : i32`.
`imvk.resource_plan` records allocation IDs, usage, required views and presented
storage. Per-result `imvk.storage_ids` and `imvk.storage_roots` arrays use -1 for
non-images and non-roots. Dynamic metadata remains in ordinary SSA operands.

A destructive writer receives separate storage when an older version remains
readable or exported. Defined contents are preserved with a complete image copy;
fresh undefined storage needs no pixel copy. Unused writer results retain the
call's observable effects. Presentation escapes through the end of recording.
Descriptor consumers remain on regular offscreen storage; a dedicated copy to
presented storage is inserted when needed.

Fresh conversions become a separate `make_image` allocation and a planned
`blit_image(source, destination)` update. This lets both image values dominate
their explicit barriers. Blits retain nearest filtering and complete mip/layer
coverage. They are backend commands, not shader compilation or LLVM lowering.

`imvk-plan-image-barriers` resolves whole-image transitions over allocation
aliases. Source scopes accumulate actual readers/writers. Destination scopes
conservatively cover all command and host stages with memory read/write access;
this keeps the existing stage/access model without claiming minimal barriers.
Explicit user transitions remain in the plan. Memory effects additionally name
the allocation root through the `imvk.image_storage` resource.

Storage and barrier passes verify and reuse intact planned input. They reject
partial mappings, changed scopes, lost dependencies, conflicting aliases and
stale usage/view information. Final verification accepts only the implemented
host arithmetic and image operations, diagnoses input attachments and invalid
blits/views/presentation metadata, and retains dynamic/device checks for runtime.
These compiler checks do not establish GPU execution support by themselves.
