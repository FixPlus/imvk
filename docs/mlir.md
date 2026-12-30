# MLIR graph compiler

MLIR is the graph compiler and editor representation. The SDK provides the
registered `imvk` dialect, compilation pipeline, `imvk-opt`, and a direct Vulkan
materializer. The legacy workflow/compiler API and temporary selector have been
removed.

## Dependencies and builds

Use LLVM/MLIR **21.1.8**, source revision
`2078da43e25a4623cab2d0d60decddf709aaea28` (`llvmorg-21.1.8`), with RTTI enabled
and LLVM exceptions disabled. imvk retains exception handling. Exceptions must
be caught before returning through LLVM/MLIR callbacks. Use matching native
`mlir-tblgen` and `llvm-tblgen` executables, also when compiling target libraries
for Windows. MSVC Release libraries use `/MD`; Debug libraries use `/MDd`.

The locked Nix packages include the compiler and native generators:

```sh
nix build .#imvk .#checks.x86_64-linux.sdk -L
nix build .#checks.x86_64-linux.installed-compiler-consumer -L
```

With installed dependencies and offline test tools:

```sh
cmake --preset sdk-release \
  -DLLVM_DIR=/prefix/lib/cmake/llvm -DMLIR_DIR=/prefix/lib/cmake/mlir \
  -DLLVM_TABLEGEN_EXE=/host/bin/llvm-tblgen \
  -DMLIR_TABLEGEN_EXE=/host/bin/mlir-tblgen \
  -DIMVK_FILECHECK_EXECUTABLE=/host/bin/FileCheck \
  -DIMVK_LIT_SOURCE_DIR=/llvm-source/llvm/utils/lit
cmake --build --preset sdk-release
ctest --preset sdk-release
```

An installed `lit`/`llvm-lit` executable can replace `IMVK_LIT_SOURCE_DIR`.
Textual lit tests and their configuration live in `tests/mlir/lit`; C++
GoogleTest unit tests live in `tests/mlir/unittests`.
Native builds discover matching generators on `PATH` when explicit paths are
omitted. The native Nix development shell and package environments
(`nix develop .#imvk` and `nix develop .#imvk-tools`) supply both generators and
an offline `llvm-lit` wrapper from the pinned LLVM source. Cross builds always
require explicit host generator paths.

On older checkouts where a package environment lacks `llvm-lit`, use plain
`nix develop` instead. Alternatively, pass
`-DIMVK_LIT_SOURCE_DIR=/path/to/llvm-source/llvm/utils/lit` to CMake using an
offline copy of the pinned LLVM source.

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

Text modules use `imvk.ir_version = 2 : i32`. `imvk.entry` marks a defined,
single-block `func.func` with no arguments. Image results require unique,
nonempty `imvk.export_name` result attributes. The context must outlive every
module and clone. A clone owns its operations, not its borrowed MLIR context.

`!imvk.image` describes a logical image version; `!imvk.format` describes a
runtime-capable format value. Counts are unsigned interpretations of signless
`i64`; validate before narrowing to Vulkan's 32-bit counts. Extents are
`vector<3xi32>` with unsigned components. Their separate `i32` kind is 1, 2, or 3.
Half-extent operations transform components and preserve the paired kind value.

Format constants use semantic channel descriptions or explicit Vulkan enum
names, as described below. Materialized images currently support uncompressed
single-plane color or pure depth; stencil is unsupported. Channel constraints
are ordered R/G/B/A/D/S. A bit width of -1 is unspecified; zero
requires absence, including when a numeric-format constraint is present.
`#imvk.view<any>` leaves view dimensionality unconstrained; its sentinel is a
compiler contract value, not a Vulkan image-view enumeration.

```mlir
module attributes {imvk.ir_version = 2 : i32} {
  func.func @frame() -> (!imvk.image {imvk.export_name = "color"})
      attributes {imvk.entry} {
    %extent = arith.constant dense<[16, 1, 1]> : vector<3xi32>
    %kind = arith.constant 3 : i32
    %one = arith.constant 1 : i64
    %format = imvk.format <r: unorm8, g: unorm8, b: unorm8, a: unorm8>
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

## Format constants

Both `imvk.format` and `imvk.format_explicit` produce `!imvk.format` and are
pure, foldable constants. Each specifies one exact registered format. They do
not request format selection; `#imvk.format_constraint` retains that role.

```mlir
%rgba = imvk.format <r: unorm8, g: unorm8, b: unorm8, a: unorm8>
%srgb = imvk.format <b: srgb8, g: srgb8, r: srgb8, a: unorm8>
%hdr = imvk.format <r: sfloat16, g: sfloat16, b: sfloat16, a: sfloat16>
%depth_stencil = imvk.format <d: sfloat32, s: uint8>
%rgb565 = imvk.format <r: unorm5, g: unorm6, b: unorm5 | pack = 16>
%rgb9e5 = imvk.format <e: exponent5, b: ufloat9, g: ufloat9, r: ufloat9 | pack = 32>
%depth24 = imvk.format <x: pad8, d: unorm24 | pack = 32>
```

Channels `r/g/b/a/d/s` carry a numeric interpretation and a bit width. Omitted
channels are absent. Numeric interpretations are `unorm`, `snorm`, `uscaled`,
`sscaled`, `uint`, `sint`, `sfloat`, `ufloat`, and `srgb`, subject to registered
Vulkan combinations. In sRGB formats alpha remains UNORM. Channel order is
significant; it is storage order for unpacked color formats and runs from
most-significant to least-significant bits within each packed word. Host
endianness determines the byte order of a packed word. `pack = 16` also covers
multiple consecutive 16-bit words. Packing must be explicit. `x: padN` is an
unused field; `e: exponentN` is a shared exponent, with the corresponding
`ufloatN` channel fields describing mantissas. Depth/stencil fields specify
aspect precision, without promising a physical byte layout.

`|` separates channels from qualifiers. Qualifiers can appear in any order;
the printer sorts them. MLIR 21 does not provide a semicolon token for custom
assembly syntax.

Compressed channels omit their widths and specify a compression scheme:

```mlir
%bc1 = imvk.format <r: unorm, g: unorm, b: unorm | compression = bc1_rgb>
%bc3 = imvk.format <r: unorm, g: unorm, b: unorm, a: unorm | compression = bc3>
%astc = imvk.format <r: srgb, g: srgb, b: srgb, a: unorm | compression = astc, block = [6, 6, 1]>
```

Schemes are `bc1_rgb`, `bc1_rgba`, `bc2`, `bc3`, `bc4`, `bc5`, `bc6h`, `bc7`,
`etc2_rgb`, `etc2_rgba1`, `etc2_rgba8`, `eac_r11`, `eac_rg11`, and `astc`.
BC/ETC/EAC derive their fixed 4x4x1 block extent; an explicitly matching extent
is accepted and omitted when printing. ASTC requires its registered block
extent, including three-dimensional EXT formats. Channel interpretations must
match the scheme, for example signed or unsigned float for BC6H.

Multiplanar formats group channels into ordered `plane<...>` descriptions.
`y/cb/cr` denote Vulkan's G/B/R components in subsampled formats:

```mlir
%two_plane = imvk.format <
  plane<y: unorm8>,
  plane<cb: unorm8, cr: unorm8 | subsample = [2, 2]>
>
%three_plane = imvk.format <
  plane<y: unorm8>,
  plane<cb: unorm8 | subsample = [2, 2]>,
  plane<cr: unorm8 | subsample = [2, 2]>
>
%ten_bit = imvk.format <
  plane<y: unorm10, x: pad6 | pack = 16>,
  plane<cb: unorm10, x: pad6, cr: unorm10, x: pad6 | pack = 16, subsample = [2, 2]>
>
%interleaved = imvk.format <y: unorm8, cb: unorm8, y: unorm8, cr: unorm8 | block = [2, 1, 1]>
```

`subsample = [2, 2]` means half resolution horizontally and vertically. The
default is `[1, 1]`. Plane order and field order are significant. Interleaved
single-plane formats describe samples within their texel block, including
repeated luma samples. Planes cannot be nested.

Vendor encodings use full, case-sensitive enum names:

```mlir
%vendor = imvk.format_explicit "VK_FORMAT_R16G16_SFIXED5_NV"
%alias = imvk.format_explicit "VK_FORMAT_A4R4G4B4_UNORM_PACK16_EXT"
%undefined = imvk.format <undefined>
```

Explicit names may also name standard formats or registered aliases. Unknown
names and `VK_FORMAT_MAX_ENUM` are rejected. The undefined sentinel is
representable but cannot back a materialized image. Neither operation bypasses
runtime format restrictions or device capability checks. Compressed,
multiplanar, and stencil descriptions are valid IR even though materializing
them is currently unsupported.

The attribute spelling reuses the same descriptor:
`#imvk.format<r: unorm8, g: unorm8, b: unorm8, a: unorm8>`. Folded vendor
attributes print as `#imvk.format<"VK_FORMAT_R16G16_SFIXED5_NV">`. Folding uses
the resolved format identity, allowing explicit standard names and aliases to
canonicalize to semantic constants. Vendor constants remain explicit.

The offline vocabulary is pinned to Vulkan-Headers **v1.4.363**, matching the
Nix toolchain: every core,
KHR, and EXT format in that registry has a semantic description; vendor formats
and aliases are available by name. `lib/graph/IR/FormatRegistry.inc` records the
source registry SHA-256. To deliberately regenerate it from a local `vk.xml`:

```sh
python3 tools/generate_format_registry.py /path/to/Vulkan-Headers/registry/vk.xml
# Check reproducibility without writing:
python3 tools/generate_format_registry.py /path/to/Vulkan-Headers/registry/vk.xml --check
```

Normal builds use the checked-in table and need no Python or registry download
for this feature. When updating the vocabulary, review generated identities,
aliases and descriptions, then run the exhaustive format round-trip tests.

IR version **2** replaces version 1's numeric `imvk.format_constant
#imvk.format<N>` syntax. Migrate saved modules to semantic descriptions or
explicit enum names and change `imvk.ir_version` to `2 : i32`. Version 1 is
rejected. The independent physical-plan schema (`imvk.planned_version`) is
version 2. C++ `GraphBuilder::format(uint32_t)` retains numeric identity input
but emits semantic or explicit operations; `formatExplicit(StringRef)` accepts
an enum name.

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
logical value are rejected. Host calls execute in graph order, including calls with no results.

`imvk/graph/Workloads.hpp` supplies `Scene`, `ComputeContext` and
`HostContext` descriptions; `imvk/graph/WorkloadRegistry.hpp` supplies the
runtime registry. Its records own context-independent contracts and factories.
`setScene`, `setCompute` and `setHost` copy typed factories and derive their
contracts with `sceneContract`, `computeContract` and `hostContract`.
Command factories provide an explicit extension path. Resolution validates a
call's declaration against its registered contract without invoking its factory.
Materialization creates an owned runtime object once per call, independent of
later registry replacement or destruction. Borrowed captures keep their usual
caller lifetime. Factory argument descriptions and spans are call-local.

Host descriptions declare ordered `inputs` and `results` lists of
`ir::HostValueKind`, each allowing zero or more entries. The supported mappings
are `integer` / `uint64_t` / `i64`, `imageKind` / `uint32_t` / `i32`,
`format` / `VkFormat` / `!imvk.format`, and `extent` / `VkExtent3D` /
`vector<3xi32>`. Signatures are fixed per declaration and checked against every
call and registry record. Host declarations have empty image bindings and result
maps; their function type encodes the complete host signature.

Factories receive `RuntimeEnvironment` and `HostContext::RuntimeInfo`, and
return `unique_ptr<MatHostContext>`. Runtime info contains ordered input handles
(`MatHostInput`, a variant of existing frame-value handles) and result types.
Copy needed handles into the returned object; the spans are borrowed only during
the factory call. Resolve inputs with `handle->use(frame)` during execution so
lazy derived metadata reconstructs after upstream changes.

`onHost(const Frame &, std::span<HostValue>)` runs once per call during each run.
Write every result slot with its declared C++ type. The runtime resets slots to
`monostate` before invocation and validates the whole batch, including supported
formats, before publishing any results. Missing or mistyped results report
`invalidDynamicValue`; callback exceptions propagate unchanged. Result spans
are borrowed for the invocation only. The runtime allocates slots and output
nodes once during materialization, and publishes changed values through existing
frame nodes to invalidate dependent images and pipelines. Publication itself
retains the existing frame-node exception guarantees.
`setHostInteger` and `setHostFormat` adapt single-result callbacks to this path.

Custom node subclasses and pointer-name import tables are no longer supported.
Create registered operations with `ir::GraphBuilder` and declare named workloads.
For uploads/readbacks or other opaque work, use a command contract and
`WorkloadRegistry::setCommand`; the executable examples are in
[ModuleRuntime.hpp](../tests/gpu/ModuleRuntime.hpp). A factory owns or borrows its
application state explicitly; serializing the module stores only its symbol and
contract. No runtime object is encoded into an attribute.

## Metadata and conversion passes

`ImageMetadataAnalysis` records each image's extent, kind, format, layer count
and mip count independently, as constant, symbolic SSA expression or unknown.
The conversion passes obtain it through MLIR's analysis manager and preserve the
cache while metadata remains unchanged. Each conversion repair invalidates the
cache before the next query; other structural passes use ordinary pass-manager
invalidation. Cached fields must be recomputed after edits or erased SSA values.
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

## Presentation through entry results

Presentation is selected by a unit `imvk.presented` attribute on one image
result of the entry function. `frame` returns the image to display; other named
results remain available as named exports. Entries with no marked result run
without presentation. At most one result may be marked, at any result position.

```mlir
func.func @frame() -> (!imvk.image {imvk.export_name = "color", imvk.presented}) attributes {imvk.entry} {
  // ... produce %color ...
  return %color : !imvk.image
}
```

In C++, use `graph.setOutputs({{"color", image, true}})`; the optional third
`NamedOutput` field defaults to false. The graph editor connects this value
through its Return node. Format/kind conversion, descriptor storage isolation,
swapchain metadata checks and the final presentation barrier apply only to the
marked return operand. Named lookup of that result follows the compiled return,
including any inserted presentation copy.

The `imvk.present` operation and `GraphBuilder::present` are removed. To migrate,
add the formerly presented value to the entry results with a unique
`imvk.export_name` and `imvk.presented`, and return it. Keep compatibility markers
on that returned value when using a dynamic swapchain format.

## Storage and synchronization plans

`imvk-compile` runs the conversion passes, storage planning, barrier planning,
barrier combining and final materializability verification. The resulting entry has
`imvk.plan_stage = "materializable"` and `imvk.planned_version = 2 : i32`.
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
combine actual uses and definitions of that storage until its next barrier,
including all compatible readers and aliased operands. Metadata queries and
offscreen exports add no access. Consecutive transitions without an intervening
access share destination stages for their execution dependency chain, with empty
access masks; an unused final transition uses bottom-of-pipe with no access.
Depth attachment contracts include writes at both early and late fragment tests.
Explicit user transitions remain in the plan. Memory effects additionally name
the allocation root through the `imvk.image_storage` resource.

Every planned image operand must belong to its storage's current barrier epoch.
Each barrier, including a same-layout dependency, consumes incoming states and
starts a new epoch for each affected storage. Its results preserve pixel contents;
ordinary writer results inherit the epoch while producing a new content version.
Unrelated storages keep their epochs. Values within the same epoch can fan out to
multiple readers; read-only operations need no artificial linear threading.

The planner rebinds later commands, metadata queries, clone metadata inputs and
returns to equivalent post-barrier states. Content liveness follows barrier aliases
so older pixels remain protected from later writers. Metadata alone does not force
a preservation copy. Scalar metadata already computed and readback snapshots stay
valid across later image barriers. MemoryEffects references keep naming the canonical
allocation root, even when actual operands must use newer state values.

Epochs are transient compiler analysis, with no serialized epoch attributes or
runtime state walk. Independent verification rejects stale operands at barrier-pass
outputs, execution planning and materialization. Legacy frozen plans must be
recompiled from logical IR; changing their version marker is not a migration.
The logical IR version remains 2, and resource/execution attribute formats are
unchanged. Barrier motion rethreads crossed metadata and invalidates derived
execution metadata when the operation sequence changes.

`imvk.barrier` takes variadic image operands and returns one corresponding image
version per operand. `old_layouts` and `new_layouts` are `array<i32>` attributes
with one layout per image. Planned `source_scopes` and `destination_scopes` are
arrays of `#imvk.access` attributes, also indexed by image. Both scope arrays
are omitted for unresolved requests. To migrate a single-image barrier, wrap
each former scalar layout and scope in its corresponding array. The existing
single-image `GraphBuilder::barrier` overload remains available; the batch
overload accepts an image range and two layout arrays.

`imvk-combine-image-barriers` runs after barrier planning. It combines barriers
when every image has distinct planned storage, preserving layout, scope and
result mappings. It may move barriers across pure metadata/arithmetic operations
and independent image allocations. It selects a common insertion point where
all image operands are defined and all result uses remain dominated, including
points between the original barriers. Storage effects on a moved image,
observable runtime/command effects, unknown effects and regions block motion.
Ordered transitions of aliased storage remain separate. Empty batches are removed.
Vulkan records each resulting batch with one image memory barrier command;
pipeline stage masks are the union of the per-image scopes. Barrier pin tooltips
show the source or destination image state using semantic Vulkan enum names.

Storage and barrier passes verify and reuse intact planned input. They reject
partial mappings, changed scopes, lost dependencies, conflicting aliases and
stale usage/view information. Final verification accepts only the implemented
host arithmetic and image operations, diagnoses input attachments and invalid
blits/views/presentation metadata, and retains dynamic/device checks for runtime.
These compiler checks do not establish GPU execution support by themselves.

## Compiled modules and Vulkan execution

`imvk/graph/Compilation.hpp` provides `graph::compile(module, options)`, returning
`mlir::FailureOr<CompiledModule>`. It verifies and clones the selected entry
(`frame` by default), then runs the full pipeline. The source remains editable;
its operations may be destroyed after compilation. The caller must keep the
source's `MLIRContext` alive through the compiled module or runtime.
Inspection handles into a compiled module are borrowed and must not be mutated.

```cpp
auto compiled = imvk::graph::compile(source.module());
if (mlir::failed(compiled))
  return;
auto runtime = imvk::graph::materializeGraph(environment, std::move(*compiled),
                                              registry);
auto color = runtime->image("color");
// Within the engine's frame-recording callback:
runtime->run(recorder, frame);
```

The convenience factory overload accepts a source `ModuleOp`, registry and compile
options. Both overloads use the same direct module backend. Named output lookup follows entry returns. Explicit value
lookup accepts only values owned by this runtime's compiled module.

All reachable factories are checked and invoked once during materialization.
Their runtime objects retain frame-node handles; changing image metadata
reconstructs those resources without rematerializing workloads. Returning a null
object or empty command reports `missingCallback`. Registry replacement affects
only newly materialized runtimes.

Host sources run once per call operation in block order on every `run`.
Their current values invalidate dependent frame objects. Counts are checked
before narrowing; image parameters, device limits, view compatibility, copy
metadata and blit features are checked before the corresponding Vulkan work.
Presentation additionally requires logical metadata to match the actual
swapchain. Unsupported input attachments and external image descriptors remain
errors.

The runtime uniquely owns recorded jobs and callback objects and releases them
on the engine thread at destruction. GPU resources belong in frame nodes, whose
submitted payloads survive through frame retirement. Callbacks borrow their
environment and may capture application state: keep borrowed resources alive
through recorded work and flush before releasing them. Release all frame-object
handles before destroying the engine. A runtime's unique ownership handle can
move while the runtime object stays at a stable address; its borrowed environment
and MLIR context must retain their lifetimes.

## Draft graph editing

`Support/Draft.hpp` provides `ir::editor::GraphDraft` for editor connections that are
not ready to become executable MLIR. It copies a logical entry into records of
operation names, typed attributes and optional input pins. It owns a module
template for declarations and entry signatures, and borrows the MLIR context.
Source operations can be destroyed after importing the draft.

Node IDs are stable positive integers, persisted as `imvk.editor_id` attributes.
Connections reference these IDs and result indices. `append` accepts an
ODS-backed operation prototype from the same context and starts with disconnected
inputs. `connect` checks operand types; `erase` disconnects downstream pins.
No null operand is inserted into an MLIR operation.
`addDeclaration` owns a copy of a named workload declaration and rejects a
conflicting contract. `contract(name)` supports compatible workload selection
without retaining a pointer into the source module.

`commit()` checks connections, topologically orders operations while preserving
the relative order of observable operations imported from the source, and builds
a new verified module. Newly appended operations are placed by their connections,
so a workload can be inserted before an existing consumer. Disconnected
graphs, cycles and ordering conflicts produce diagnostics. Committed operations
carry editor IDs in their locations so compilation diagnostics can refer back
to the source node. Compilation and materialization are separate steps: an
editor must retain its last working runtime until a candidate has compiled and
recorded successfully.

## Example editor

Enable `IMVK_BUILD_TOOLS` to build the MLIR editor. Shader generation still requires the pinned linkage-enabled
glslang fork. The Nix package supplies matching tools and complete example data:

```sh
nix build .#imvk-tools -L --no-write-lock-file
result/bin/graph_editor --check-assets
timeout 90 result/bin/graph_editor --smoke-frames 30 --smoke-editor
```

The default **Neon Workshop** is a generated 3D gallery with metallic spheres,
a glowing ring, steps, and an animated display. No external assets are needed.
`Workshop.cpp` builds its ordinary MLIR source and supplies named workloads:

- An animation host feeds milliseconds into a procedural pattern compute pass.
- The original texture branches through clone/copy operations and a custom
  command copy before a selectable compute effect. The processed texture drives
  a real surface in the gallery.
- The gallery renders linear RGBA32F HDR color, normals, and stored D32 depth.
- Image extent queries and half extents drive bright extraction and two blur
  passes. Graph resizes use nearest blits; the blur is implemented by compute.
- A 32 x 18 luminance image samples the HDR scene. Its readback feeds a host
  geometric-mean exposure calculation, then the final GPU composite. Exposure
  uses integer milli-units: 1000 means 1x. This intentionally demonstrates a
  same-frame GPU/host/GPU wait, even though readback traffic is small.
- The composite adds bloom, tone maps, and includes a depth/normals inset.
  Conversion to the host-provided surface format precedes presentation.

Named outputs are `color`, `texture`, `original`, `hdr`, `bloom`, and
`diagnostics`. Scene preview's output selector recompiles the display connection
without changing the editable graph. HDR previews show the raw values; choose
`color` for the tone-mapped result. The Experiments button lists starter edits:

1. Select the shuffle workload and change it to `compute.invert` or
   `compute.posterize`; compatible choices retain connections.
2. Reconnect the gallery texture input to `original`, or insert another effect.
3. Change `compute.composite` to `compute.comparison` for a before/after split.
4. Connect the labelled manual-exposure constant to the compositor parameter.
   Remove the exposure host and its readback node too to eliminate the host wait;
   observable nodes continue to run even when their results are unused.
5. Reconnect half extents to the screen extent, or insert another Half extent
   node for quarter-resolution processing.
6. Keep an older image connected downstream while inserting a writable effect
   on it, then inspect the compiler's preservation copies and barriers.

Apply changes to run edits. F1 shows the complete image; hold right mouse to
look, use W/A/S/D to move, Space/Ctrl vertically, and Shift for faster motion.
The existing `--scene NAME|PATH` option selects another glTF subject for the
same processing graph. Arrays, volumes, and mip-chain authoring remain separate
experiments; the default uses single-layer, single-mip 2D color/depth images.

The editor uses typed draft pins and stable node IDs. Edit constants, reconnect
pins, or create operations from the background menu, then apply the changes.
Workload choices require matching resource contracts. Incomplete graphs and
cycles stay in the draft; diagnostics can focus their source nodes. The source
and compiled MLIR windows show the last committed source and actual resource
plan. F1 switches between the editor and original scene.

Compilation and registry errors keep the active runtime. A candidate is promoted
after its first successful recording. If that recording fails, its commands are
discarded and the previous runtime remains active. With a swapchain, the engine
consumes the acquired semaphore and presents without those command buffers
before rethrowing the recording error. GPU payload retirement requires recording
to have closed and completion of the frame's submissions to have been observed;
its final submission fence covers earlier commands on that queue. This does not
prove presentation completion; see the [frame lifetime contract](lifetimes.md#frames-and-replacement).

`--smoke-editor` requires at least 30 smoke frames and exercises a disconnected
edit, repair, failed callback recording, presentation-mode changes, compatible
scene selection, a window resize with swapchain reconstruction, and named output
metadata. It also renders the independent editor recovery view and reapplies
the source graph, then adds a readback and verifies window keyboard/mouse input
after recompilation moves the editor rendering offscreen. It switches through the
F1 original-scene path and back, checking keyboard/mouse delivery in both views.
The opt-in GPU/display CTest lane runs this sequence with synchronization
validation and a 90-second timeout.

With examples and `BUILD_TESTING` enabled, `imvk_graph_editor_ui_tests` also runs
without a GPU or display. It submits pointer and keyboard events across frames
using the production presentation code and pinned ImGui/node-editor. The cases
check disjoint UI handles, pin geometry and icon fill, link gestures, popup
coordinates, and host resizing with assertions and ID-conflict detection enabled:

```sh
cmake --build build --target imvk_graph_editor_ui_tests
ctest --test-dir build -R '^imvk\.ui\.' --output-on-failure --no-tests=error
```

These tests supplement native pointer and DPI checks and the runtime smoke.
SDK-only and compiler-only builds do not depend on the example UI libraries.

### Graph editor debugging workspace

The Layout selector offers **Compact** (default) and **Original** independently
for the editable and compiled graph tabs. Changing it immediately rearranges
the active graph; Untangle reuses that tab's selected algorithm. Preferences
survive imports, recompilation, and GUI-context recreation during the session.
Original restores dependency columns: fixed 420-pixel columns for source nodes,
and measured column widths for compiled nodes. It retains the old vertical
stacking and does not fold long chains into rows. Fit only adjusts the view.

Compact uses the same layout engine in the editable and compiled views. It groups allocation, metadata, arithmetic and barrier nodes near their
consumers, orders branches to reduce crossings, and uses measured node bounds
for spacing. Long chains and wide ranks fold into multiple rows, with alternate
rows flowing in opposite directions; follow the directed links across a fold.
The row packing balances the current canvas aspect ratio, fitted readability,
and cable length. Layout is deterministic for the same graph, dimensions and
canvas ratio. Initial/imported graphs are laid out automatically; manual
positions survive ordinary redraws, Fit, and window resizing. Press Untangle to
repack for a new canvas shape. Incomplete drafts, disconnected nodes and cycles
remain drawable without altering the source graph or its diagnostics.

The editor places numbered source/compiled MLIR tabs to the left of the graph,
and a tabbed inspector below it. Drag the vertical and horizontal dividers to
resize the panels. The code panels have independent scrolling and a Copy IR
button. The scene preview remains an auxiliary window, and F1 switches between
the editor and the original scene.

Diagnostics retain their severity, phase, message and original MLIR location.
Selecting one focuses the source node and highlights its code line, node, pins
and links. An explicitly named operand highlights that exact input and its
producer; other operation errors highlight the connected context. Global errors
do not invent a source node. Complete attempted source is captured before MLIR
verification. An incomplete draft is shown as a labelled generic MLIR listing
with `%missing_*` placeholders, since disconnected inputs cannot form executable
IR. The displayed source and compiled graph describe the latest Apply attempt;
the previous working runtime stays active when an attempt fails.
If an active graph fails before reaching its GUI pass, a small independent
editor-only graph presents the diagnostics so the source can still be repaired
and applied. The Runtime tab retains the failed graph's statistics in this view.

The read-only compiled graph shows every operation and typed SSA dependency.
Image edges and pins include physical storage IDs (`S0`, `S1`, ...); the same ID
on multiple values indicates shared storage. Source operations use blue title
bars, storage roots teal, barriers amber, transfers/conversions purple, and other
generated operations grey. Generated operations also carry an `inserted` label.
Selecting a compiled node selects its IR line; the Selected operation inspector
shows its full operation and source provenance. Graph layout/navigation remain
available; creation, deletion and parameter editing are disabled in this view.
Pins use the source graph's type icons and semantic labels, with inputs aligned
left and outputs aligned right in paired rows. Image labels retain their storage
IDs; hover a pin to inspect its exact MLIR type.

Compilation / resources lists operation counts, barriers, copies, blits,
logical image SSA values and unique physical storage slots. Payload estimates
count each owned slot once and sum all mips and layers. Common uncompressed
color formats and D16/D32 are estimated; dynamic metadata, other encodings and
overflow remain unknown. Estimates exclude allocation alignment/padding,
frames-in-flight copies, and external swapchain memory. They are not Vulkan
allocation sizes. Compilation and materialization CPU durations are separate.

Runtime shows frame interval, total CPU command-recording time, optional CPU
time per executed operation, a bounded 240-frame history, actual image metadata,
allocation/replacement counts and allocator bytes. These stage timings include
callbacks and lazy resource creation; they do not measure GPU execution. The
editor enables detailed collection by default; disable it with Collect CPU stage
timings. SDK callers opt in through `Runtime::setProfilingEnabled`;
`statistics()` returns the latest completed or failed recording snapshot.

Owned allocation bytes come from `vkw::Allocation::allocationSize()`. They include
all frames-in-flight image copies and retired copies until deferred destruction.
An initial allocation of each copy is counted once; recreating an existing copy
also counts as a replacement. Per-resource peak bytes include such overlaps;
the aggregate peak is the maximum observed at frame end. Swapchain memory,
image views, callback-private resources and unused allocator block space are
excluded. Failed recordings retain their executed-stage and allocation data.

## Portable Windows compiler SDK

The MLIR cross packages use the same LLVM/MLIR 21.1.8 revision as the
native compiler. Native TableGen executables run on Linux; the SDK contains
Windows x64 static libraries built with RTTI, without LLVM exception handling,
and with Release `/MD`. imvk retains C++ exception handling.

After explicitly accepting the Microsoft SDK terms as described in
`AGENTS.md`, build the compiler-enabled artifacts with command-local acceptance:

```sh
VKW_ACCEPT_MSVC_LICENSE=1 nix build --impure --no-write-lock-file \
  .#imvk-windows-msvc-dist .#imvk-tools-windows-msvc-dist \
  '.#imvk-windows-msvc^tests'
```

The SDK archive includes the required LLVM/MLIR headers, generated headers,
libraries, CMake exports and notices. Every imported target is checked after
relocation. The compiler-only consumer under
`share/imvk/compiler-consumer` parses, compiles and inspects a named output
without linking the Vulkan runtime. Component-only consumers remain separate.

The copied test bundle contains the target `imvk-opt.exe`, `FileCheck.exe`,
MLIR GoogleTests, textual fixtures and an offline copy of lit. Running it on
Windows requires Python 3 on `PATH`, CMake, and the x64 Visual C++ redistributable.
It does not download test dependencies. `verify-windows.ps1` also needs an x64
MSVC developer environment when `-Sdk` is supplied. It builds and executes both
the aggregate/component consumers and the compiler-only consumer from the moved
SDK. `-Tools` checks installed resources from an unrelated working directory;
`-Render` additionally runs the bounded editor smoke on a suitable Vulkan
driver and interactive desktop. Cross-linking alone does not establish runtime
support.

## Execution plans and readback values

The compiler emits `imvk.execution_version = 1 : i32` and an
`imvk.execution_plan` entry array alongside the image resource plan. Each source
operation has a host/GPU/readback classification, producer batch ID, cut flag,
wait-batch list and final-suffix flag. `imvk-plan-execution` builds this plan after
storage and barrier planning; materializability verification checks it against
the lowered operations and rejects stale or unknown execution metadata. The
already-planned compile path also checks execution plans. Compiler-only users do
not acquire Vulkan runtime dependencies.

`imvk.readback_image` takes an image version and produces `!imvk.readback`.
It declares a transfer-source pixel access; host calls may consume the snapshot,
but cannot produce one. Readbacks participate in version preservation and usage
planning, and block barrier motion across their visibility boundary. The runtime
owns their staging layout and synchronization. Scalar host operands on GPU calls
follow image operands and do not alter the resource result-binding map.

Required readback cuts are automatic. Optional `CompileOptions` batch budgets
produce additional offscreen boundaries, leaving the presented-storage suffix
intact. The plan dump is the frozen compiled IR, so batch IDs and host waits can
be inspected directly. Execution retains fixed topology; host values can change
resource metadata and recording parameters without rematerializing workloads.
