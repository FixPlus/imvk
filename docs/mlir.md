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
