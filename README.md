# imvk

`imvk` is a modular C++23 Vulkan rendering library built on
[vkw](https://github.com/FixPlus/vkw). It provides core rendering infrastructure,
graphics and copy operations, and graph-based workflows, with a GLFW/Dear ImGui
graph editor tool.

See [lifetimes and threading](docs/lifetimes.md) for ownership, shutdown and a
compilable SDK usage example. [Upload and queue handoff](docs/transfers.md)
describes the supported conservative graphics upload path.

See [architecture and component boundaries](docs/architecture.md) for the graph
compilation/execution model and the compiler/runtime boundary.

See [supported use and a compute graph example](docs/support.md) for runtime
requirements, image restrictions and executable examples.

## Compute support

`imvk.compute_pass` is implemented through the graphics-backed runtime
backend. The reserved `imvk::ComputeEngine` is unavailable: its constructor is
deleted and `ComputeEngine::available` is false. There is no dedicated compute
component target or standalone compute-queue dispatch API.

## Graph image support

The backend supports complete single-sample 1D/2D/3D images, 1D/2D arrays,
all mip levels, uncompressed single-plane color formats and pure depth formats.
Stencil, combined depth/stencil, compressed, multiplane, cube, sparse and
protected images are rejected. Conversion uses nearest-filter Vulkan blits;
integer signedness and depth formats must be compatible, and device format
features are checked at execution.

See [developer checks and named SDK presets](docs/development.md) for a
lightweight CMake build and optional instrumentation.

## Build

Graph compilation uses pinned LLVM/MLIR 21.1.8 and matching native TableGen
tools. See [the module API and tool setup](docs/mlir.md). Base-only consumers
remain independent of LLVM/MLIR discovery.

Generic image helpers are available from `imvk/utils/ImageSupport.hpp` through
the independent `imvk::utils` component. Graph execution uses the `Runtime`
interface returned by `materializeGraph` with unique ownership; see
`imvk/graph/Runtime.hpp`, `RuntimeObjects.hpp`, and `WorkloadRegistry.hpp`.
Draft editing, debug inspection and statistics headers live in `imvk/graph/Support`.

Use Nix 2.27+ with `nix-command` and `flakes` enabled on Linux or WSL:

```sh
git clone --recurse-submodules https://github.com/FixPlus/imvk.git
cd imvk
nix build .#imvk
```

Build and run the tools (requires a Vulkan 1.3 driver and display):

```sh
nix build .#imvk-tools --out-link result-tools
./result-tools/bin/graph_editor
```

For Windows x64 archives, run in Linux/WSL after accepting the Microsoft SDK terms:

```sh
VKW_ACCEPT_MSVC_LICENSE=1 nix build --impure \
  .#imvk-windows-msvc-dist .#imvk-tools-windows-msvc-dist
```

See [AGENTS.MD](AGENTS.MD) for development, CMake, configuration, and validation
instructions.

[Manual performance measurements](docs/performance.md) cover graph sizes and
actual streaming submissions before algorithm or allocator optimization.

## License

[MIT](LICENSE). Bundled dependencies retain their own licenses.
