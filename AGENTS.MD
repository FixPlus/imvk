# AGENTS.MD

## Project overview

`imvk` is a modular C++23 Vulkan rendering library built on `vkw`. Its static
library components cover core rendering infrastructure, graphics, copy
operations, and graph-based workflows. The repository also includes a GLFW/
Dear ImGui example application and CTest-based graph pass tests.

## Prerequisites

- CMake 3.25 or newer and a C++23-capable compiler
- CMake packages for `vkw` 0.0.4+ and Boost 1.91
- LLVM/MLIR 21.1.8 (revision `2078da43e25a4623cab2d0d60decddf709aaea28`),
  RTTI ON, LLVM EH OFF, and matching native `mlir-tblgen`/`llvm-tblgen`;
  FileCheck and offline lit for textual compiler tests. See [MLIR setup](docs/mlir.md).
- For tests: an installed GoogleTest CMake package, or an offline source tree
  supplied through `IMVK_GOOGLETEST_SOURCE_DIR`; Nix supplies its pinned package
- For tests: GoogleTest (`GTest` CMake package), or an offline source tree via
  `-DIMVK_GOOGLETEST_SOURCE_DIR=<path>`; tests never download dependencies.
- For tools: Python 3 (host interpreter for generated demo assets), GLFW 3.3+,
  GLM, Vulkan-Utility-Libraries enum helper headers,
  and initialized Dear ImGui,
  imgui-node-editor, and tinygltf submodules
- For generated example shaders: the pinned linkage-enabled FixPlus glslang
  fork, not stock Vulkan SDK glslang. Set `IMVK_GLSLANG_VALIDATOR` explicitly;
  incompatible or missing tooling fails configuration when shaders are enabled

If dependencies are installed under a custom prefix, pass it through
`-DCMAKE_PREFIX_PATH=<prefix>` or use the appropriate CMake toolchain file.

Nix is the pinned dependency/build entry point on Linux and WSL (Nix 2.27+,
`nix-command` and `flakes`). Detailed outputs, shells, Windows cross builds,
SDK acceptance, deployment and validation commands are documented below. See [runtime support](docs/support.md) and keep validation evidence in CI logs;
evaluation and cross-linking do not establish native/runtime support.

## Configure, build, and test

Run commands from the repository root:

```sh
git submodule update --init --recursive
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --config Debug --parallel
ctest --test-dir build -C Debug --output-on-failure
```

Use `Release` instead of `Debug` when needed. For single-configuration
generators, set `-DCMAKE_BUILD_TYPE=Debug` while configuring and add build
subdirectories like `build/Debug` for different configs; the `--config` and
`-C` arguments are harmless or may be omitted.

For SDK-only builds, pass `-DIMVK_BUILD_TOOLS=OFF` and
`-DIMVK_BUILD_SHADERS=OFF`; `BUILD_TESTING` remains independent. Tools install
their default scene, texture, shader manifest, and binaries under `share/imvk`.
Use `IMVK_ASSET_ROOT` for an explicit runtime override and
`graph_editor --check-assets` for a no-GPU data check. The ignored local `assets/` directory is
not a package input. Rendering smoke uses `graph_editor --smoke-frames 3` with an
external timeout and requires a suitable Vulkan 1.3 driver and display.

### Windows/MSVC configuration notes

- Do not replace CMake's default `CMAKE_CXX_FLAGS` when adding options. MSVC
  builds require exception handling (`/EHsc`); without it, Boost detects
  `BOOST_NO_EXCEPTIONS`, and code using Boost.StaticString can fail to link with
  an unresolved `boost::throw_exception` symbol. Prefer target-level options,
  for example `target_compile_options(<target> PRIVATE /FS)`. If repairing an
  existing cache that contains only `/FS`, reconfigure it with:

  ```powershell
  cmake -S . -B build `
    -DCMAKE_CXX_FLAGS="/DWIN32 /D_WINDOWS /EHsc /FS"
  ```

  A correctly generated Visual Studio project reports synchronous exception
  handling (`<ExceptionHandling>Sync</ExceptionHandling>`). Rebuild affected
  static libraries after correcting the flag because Boost's behavior is
  selected while compiling them, not while linking the executable.

- Match prebuilt dependencies to the selected configuration and MSVC runtime.
  In particular, do not link a Release-only GLFW package into a Debug build.
  Release GLFW normally requests `MSVCRT`, while Debug targets use `MSVCRTD`;
  mixing them produces linker warning `LNK4098`. Point `glfw3_DIR` at a Debug
  installation for Debug builds, or preferably use a package installation that
  exports both Debug and Release imported configurations:

  ```powershell
  cmake -S . -B build -DBUILD_TESTING=ON `
    -Dglfw3_DIR="<debug-or-multi-config-glfw>/lib/cmake/glfw3"
  ```

  For configuration-specific dependency installations, use separate build
  directories (for example `build/Debug` and `build/Release`) with matching
  `glfw3_DIR` values. `dumpbin /directives <library>.lib` can be used to inspect
  whether a library requests `MSVCRT` or `MSVCRTD`.

## Development notes

- Public headers live in `include/imvk`; implementations live in `lib`.
- Internal application utilities live in `utils` (not exported with the SDK);
  the graph editor and its application shaders live in `tools/graph_editor`.
  Shared utility shaders live in `utils/shaders`. The
  `IMVK_BUILD_TOOLS` option enables the utilities and graph editor.
- Add tests under `tests` and register them with GoogleTest and `gtest_add_tests` in
  `tests/CMakeLists.txt`.
- Initialize every materialization artifact (`MatNode`, `MatImage`, image views,
  descriptors and other values) exactly once per compilation. Workload factories
  run during materialization, never during recording. Callbacks retain the handles
  they need by value; factory argument spans/descriptions are only valid during
  the factory call. Frame object nodes handle resource reconstruction and lifetime
  dependencies; do not track image signatures or rematerialize workloads when
  underlying image allocations change.
- Avoid friend classes/functions unless genuinely necessary. Prefer a suitable
  public interface instead of granting privileged access to implementation types.
- Follow the repository's LLVM-based `.clang-format` style.
- Do not edit third-party sources under `utils/external` unless explicitly
  updating a submodule.
- Engine runtime code is performance critical. Review recording, submission,
  resource reconstruction and retirement changes for extra allocations,
  copies, reference-count traffic, locking and repeated work. IR compilation
  and tools are less latency sensitive; do not carry their allocation patterns
  into the runtime. Measure performance claims with the existing benchmarks.
- Prefer values or unique ownership with explicit, scoped borrowing. Use
  `shared_ptr` only for actual independent shared ownership, with a documented
  reason; this also applies to tests. For frame-bounded resources, reuse
  `FONode`, `Ref`, `FOUses` and the engine garbage collector. Express lifetime
  dependencies as parent/child `FOUses` edges. Do not invent another frame
  retention queue or reference-counting mechanism. Garbage-collected payloads
  must not copy or release engine-thread frame handles.
- Write exception-safe and exception-neutral code. Let exceptions from user
  callbacks, dependencies and allocation propagate unchanged. Catch only a
  specific exception owned by the operation that this scope can handle; do not
  broadly catch and translate `std::exception` or `...`. Use RAII and
  `boost::scope::scope_exit` / `boost::scope::scope_fail` for cleanup,
  rollback and finalization instead of catch-and-rethrow cleanup. Scope guards
  must not throw, including while collecting failure statistics. Reserve any
  required storage before work begins. The swapchain's recovery submission
  preserves and rethrows the original exception after consuming acquisition;
  it is not an exception translation boundary. Terminal application reporting
  is separate from library exception handling.
- Follow the detailed [ownership contract](docs/lifetimes.md) and
  [exception-safety guidance](docs/development.md) when changing these paths.

## Nix workflows and package validation

## Nix prerequisites and source checkout

Use Nix **2.27 or newer** on `x86_64-linux` or `aarch64-linux`, with
`nix-command` and `flakes` enabled. See the [official installation guide](https://nix.dev/install-nix).
On Windows, run Nix inside an x86-64 Linux WSL distribution. Nix does not run
natively on Windows in this workflow. The Windows target is x64 with the MSVC
ABI, produced by Linux-hosted `clang-cl`/`lld-link` and vkw's Microsoft SDK
toolchain; it is not a MinGW build.

Add this to `~/.config/nix/nix.conf` if the features are not already enabled:

```ini
experimental-features = nix-command flakes
```

```sh
git clone --recurse-submodules https://github.com/FixPlus/imvk.git
cd imvk
# Also run this after switching to a revision with changed gitlinks:
git submodule update --init --recursive
nix flake show --no-write-lock-file
nix flake check --all-systems --no-build --no-write-lock-file
```

`flake.lock` pins Nixpkgs, vkw, and the linkage-enabled glslang fork. Nix 2.27+
fetches this flake's submodules, and the vkw input explicitly enables submodules.
Configure/build phases do not initialize submodules or download dependencies.
Local Git flakes include tracked changes but omit new untracked files; add new
build inputs to Git before evaluating them. Ignored build directories and the
old local `assets/` directory are deliberately excluded.

## Native Linux packages and development

```sh
nix build .#imvk .#imvk-tools .#glslang-linkage -L --no-write-lock-file
nix flake check -L --no-write-lock-file
nix build .#imvk-tools --out-link result-tools
(cd /tmp && /absolute/path/to/imvk/result-tools/bin/graph_editor --check-assets)
```

The default package, also named `imvk`, installs the Release SDK without GUI or
shader tools. `imvk-tools` installs `graph_editor`, its shaders, a small default
scene, and its checker texture. `glslang-linkage` is a native build-platform
compiler from the pinned FixPlus fork. Checks build the individual CPU graph/base cases in
Release and Debug, installed aggregate/component consumers, and shader linkage
fixtures. Graph and installed consumer checks do not require a GPU.

Run the same CMake workflow with the packaged dependencies in the native shell:

```sh
nix develop
cmake -S . -B build/nix-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug \
  -DBUILD_TESTING=ON -DIMVK_BUILD_TOOLS=OFF -DIMVK_BUILD_SHADERS=OFF
cmake --build build/nix-debug --parallel
ctest --test-dir build/nix-debug --output-on-failure --no-tests=error
cmake --install build/nix-debug --prefix "$PWD/build/sdk"
cmake -S nix/tests/consumer -B build/consumer -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug -DCMAKE_PREFIX_PATH="$PWD/build/sdk"
cmake --build build/consumer --parallel
ctest --test-dir build/consumer --output-on-failure --no-tests=error
```

For source-tree tools, enable tools/shaders and pass the native compiler
path explicitly. `IMVK_DEVELOPMENT_ASSET_ROOT` is an optional development override
for multi-configuration or custom build layouts:

```sh
nix develop --command bash -c '
  cmake -S . -B build/nix-tools -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DIMVK_GLSLANG_VALIDATOR="$IMVK_GLSLANG_VALIDATOR" \
    -DIMVK_DEVELOPMENT_ASSET_ROOT="$PWD/build/nix-tools/share/imvk"
  cmake --build build/nix-tools --parallel
'
```

No cache credentials are needed. Both Linux architectures require executable
builders for their tests; evaluating another system with `--all-systems` does
not execute or verify it.

## Windows MSVC ABI cross packages

Microsoft SDK acceptance is an explicit user decision inherited from vkw. After
meeting that requirement, set `VKW_ACCEPT_MSVC_LICENSE=1` on the intended commands
and use `--impure`. Neither native Linux builds nor the shells set acceptance
on your behalf. Windows attributes are absent during pure evaluation.

```sh
VKW_ACCEPT_MSVC_LICENSE=1 nix flake show --impure
VKW_ACCEPT_MSVC_LICENSE=1 nix build --impure -L \
  .#imvk-windows-msvc .#imvk-tools-windows-msvc \
  '.#imvk-windows-msvc^tests' \
  .#imvk-windows-msvc-dist .#imvk-tools-windows-msvc-dist
VKW_ACCEPT_MSVC_LICENSE=1 nix flake check --impure -L
VKW_ACCEPT_MSVC_LICENSE=1 nix develop --impure .#windows-msvc
```

The cross shell exposes `IMVK_MSVC_TOOLCHAIN`, `IMVK_MSVC_CMAKE_FLAGS`, and the
native `IMVK_GLSLANG_VALIDATOR`. The flag string contains the package's
shell-quoted dependency paths. In that shell:

```sh
unset CC CXX CFLAGS CXXFLAGS CPPFLAGS LDFLAGS
eval "set -- $IMVK_MSVC_CMAKE_FLAGS"
cmake -S . -B build/msvc -G Ninja "$@" \
  -DIMVK_BUILD_TOOLS=ON -DIMVK_BUILD_SHADERS=ON -DBUILD_TESTING=ON
cmake --build build/msvc --parallel
# Execute the resulting tests only on Windows, using a copied test bundle.
```

The package's configure/build phases are the reference for this cross workflow.
All target libraries use Release `/MD` (`MultiThreadedDLL`). Windows Debug,
Windows ARM64, and the MinGW ABI are outside this migration's initial scope.

The SDK output has headers, five component `.lib` archives (including `graph_ir`), CMake exports, and
`vkwrt.dll`. Its separate `tests` output contains the graph/base test executables,
`vkwrt.dll`, a relative `CTestTestfile.cmake`, and `verify-windows.ps1`. Linux
builds inspect PE/COFF/import/CRT information and cross-link an installed
consumer; they do not execute Windows tests. Shader compilation always runs the
Linux compiler, including during Windows builds.

Build the portable archives and copy the exact artifacts to Windows:

```sh
VKW_ACCEPT_MSVC_LICENSE=1 nix build --impure .#imvk-windows-msvc-dist --out-link result-sdk-dist
VKW_ACCEPT_MSVC_LICENSE=1 nix build --impure .#imvk-tools-windows-msvc-dist --out-link result-tools-dist
VKW_ACCEPT_MSVC_LICENSE=1 nix build --impure '.#imvk-windows-msvc^tests' --out-link result-tests
# Dereference the Nix symlinks when copying the tests directory to Windows:
cp -RL result-tests /path/accessible/to/Windows/imvk-tests
```

The archive names are `imvk-sdk-windows-x64.zip` and
`imvk-tools-windows-x64.zip`, each containing a correspondingly named root
directory (`imvk-sdk` or `imvk-tools`). Manifests record source revisions,
configuration, ABI, runtime requirements, and file hashes. The SDK archive merges
the required development headers/configs and vkw import/runtime files into a
relocatable prefix. The Microsoft SDK is a build input and is not included.

Install the Visual C++ x64 Redistributable for `/MD` applications. Rendering also
needs a suitable Vulkan 1.3 driver/loader and interactive desktop. In an **x64
MSVC developer PowerShell** with CMake and NMake available:

```powershell
Expand-Archive .\imvk-sdk-windows-x64.zip C:\imvk-validation\sdk
Expand-Archive .\imvk-tools-windows-x64.zip C:\imvk-validation\tools
# imvk-tests is the copied tests output, or extracted CI test-bundle archive.
& C:\imvk-validation\imvk-tests\verify-windows.ps1 `
  -Sdk C:\imvk-validation\sdk\imvk-sdk `
  -Tools C:\imvk-validation\tools\imvk-tools
# Add -Render only on a machine with a suitable driver and display.
```

The script runs the cross-built CPU graph/base tests, builds/runs the installed
consumer with Microsoft's compiler in Release `/MD`, and checks example data
from an unrelated directory. `-Render` additionally renders three frames.
`-ConsumerBuildRoot C:\imvk-validation\build` chooses the consumer's scratch
directory. `-TestBundle` lets the repository's verifier target a copied bundle.
Windows execution and MSVC interoperability evidence are separate from a
successful Linux cross-link. Wine is supplemental evidence only.

## Runtime resources and rendering

The installed data root is `share/imvk` relative to the executable's install
directory. Linux packages wrap the executable with a default store data root.
`IMVK_ASSET_ROOT` explicitly overrides that root on both platforms. Shaders,
`shaders.manifest`, `image2.png`, and the scene all use this root;
the process working directory is never a resource-location prerequisite.

```sh
graph_editor --check-assets
timeout 90 graph_editor --smoke-frames 3
IMVK_ASSET_ROOT=/absolute/data/root graph_editor --scene Sponza
graph_editor --scene /absolute/path/to/model.gltf
```

`--scene NAME` searches `NAME/glTF/NAME.gltf` or `.glb` below the asset root;
an explicit `.gltf`/`.glb` path can load an external scene. The default scene and
texture are generated at build time by `tools/graph_editor/generate_demo_assets.py` into
`<build>/share/imvk`; only the generator and text notices belong in source
control. CMake requires a host Python 3 interpreter for example builds. No
external download is needed. External scenes remain the
user's responsibility, including their buffers, textures, and notices.

`--check-assets` checks the complete shader manifest, SPIR-V headers, the PNG
signature, and scene parsing without creating a Vulkan device or display.
`--smoke-frames N` runs the real render path for N frames and waits for submitted
work to complete; use an external timeout to bound driver hangs. A display or
driver that lacks required features is an unresolved rendering gate, even when
the graph/data checks pass. Production packages do not force a software GPU ICD.

## Installed CMake SDK and retained native builds

SDK consumers use C++23 transitively and do not need example dependencies:

```cmake
find_package(imvk 0.1 CONFIG REQUIRED)
target_link_libraries(my_application PRIVATE imvk::imvk)
```

Available component targets are `imvk::base`, `imvk::graphics`, `imvk::copy`,
`imvk::graph_ir` and `imvk::graph`. The compiler-only `graph_ir` target carries LLVM/MLIR without vkw/graphics/Boost;
the runtime targets carry their public component dependencies. Request
`find_package(imvk COMPONENTS base CONFIG REQUIRED)` for a base-only closure
that does not discover LLVM/MLIR.
Keep the SDK's dependencies discoverable through `CMAKE_PREFIX_PATH` when using
a native install outside Nix.

The native Windows CMake workflow remains supported. Use CMake 3.25+, a C++23
compiler, vkw and Boost 1.91 packages, pinned LLVM/MLIR and native generators,
and matching-config dependencies. Match Debug `/MDd` and Release `/MD` LLVM
libraries when building with MSVC. A
library-only build needs no GLFW, GLM, example submodules, or shader compiler:

```sh
cmake -S . -B build/native-sdk -DBUILD_TESTING=ON \
  -DIMVK_BUILD_TOOLS=OFF -DIMVK_BUILD_SHADERS=OFF
cmake --build build/native-sdk --config Debug --parallel
ctest --test-dir build/native-sdk -C Debug --output-on-failure --no-tests=error
cmake --install build/native-sdk --config Debug --prefix /desired/sdk/prefix
```

Tools require GLFW, GLM, Vulkan-Utility-Libraries enum helper headers, all
three example submodules, and the **pinned
linkage-enabled FixPlus glslang fork**. Stock Vulkan SDK glslang is incompatible
with the library fragments. Set `IMVK_GLSLANG_VALIDATOR` to the compatible native
executable. Missing or incompatible tooling fails configuration. Explicitly
set `IMVK_VULKAN_ENUM_HELPER_INCLUDE_DIR` if `vulkan/vk_enum_string_helper.h`
is installed outside the dependency prefixes or Vulkan SDK include directory.
Explicitly setting `IMVK_BUILD_SHADERS=OFF` is intended for externally supplied complete
shader data, not a complete example package. Retain the MSVC `/EHsc`, `/FS`, and Debug/Release CRT guidance above.

## CI and dependency updates

`.github/workflows/nix.yml` builds and checks locked sources on native Linux
x86-64 and AArch64 runners, exercises shell commands, and retains logs. Its
test-only Mesa/Xvfb smoke uses the same pinned Nixpkgs revision; rendering
failures stay visible with driver diagnostics.

Windows cross CI is enabled only by the explicit repository variable
`VKW_ACCEPT_MSVC_LICENSE=1`. Only that job sets the environment flag. It uploads
the exact SDK/example archives and test bundle consumed by a Windows MSVC job.
The Windows hosted runner checks graph execution, MSVC interoperability, and
data lookup; it does not claim graphical rendering. A separate optional
`imvk-vulkan` self-hosted Windows runner can run rendering when repository
variable `IMVK_ENABLE_WINDOWS_RENDER=1` is set, on push/manual runs. Until that
executes successfully, Windows rendering acceptance remains open. Disabled SDK
jobs are reported as skipped, not passing platform evidence.

To update dependencies deliberately, edit the immutable input revision URLs,
then run `nix flake update` and review `flake.lock`. Keep
`vkw.inputs.nixpkgs.follows = "nixpkgs"`; verify the resulting Boost/toolchain
versions and vkw API compatibility. Change submodule gitlinks explicitly rather
than following branches. Re-run native/cross consumers, graph/shader checks,
runtime checks, archive relocation, and deliberate identical-input rebuild/hash
comparisons, and record new revisions/results in the validation logs.

For deliberate rebuilds (rather than cache hits), use clean locked sources:

```sh
bash nix/scripts/rebuild-compare.sh .#imvk
VKW_ACCEPT_MSVC_LICENSE=1 bash nix/scripts/rebuild-compare.sh --impure .#imvk-windows-msvc-dist
```

For AArch64 rendering under QEMU in WSL, the migration ledger records a
memory-capped test-only Mesa configuration (`LP_NUM_THREADS=1`,
`GALLIVM_PERF=nopt`). Keep those settings out of production packages and remove
any temporary binfmt handler after its validation jobs finish.

The project is MIT licensed; install `LICENSE` with the SDK and keep bundled
dependency notices intact.

## Logs and temporary files

If you need to create log or a temporary file (e.g. for a plan to implement and track) create and use 
`.plan` directory which is explicitly ignored in `.gitignore`
Do not add any temporary files into main unignored tree.

## Persistent IDE workspace

`.ideenv/` is an explicitly persistent, ignored workspace reserved for IDE
development setup. Keep IDE dependency installations in `.ideenv/deps`, native
helper tools and offline runtimes in `.ideenv/tools`, required dependency sources
in `.ideenv/src`, and IDE build trees/generated assets in `.ideenv/build`.
References to other persistent system installations are allowed. IDE presets and
their dependencies must not rely on `.plan` surviving cleanup. Do not treat
`.ideenv` as temporary storage or remove it during routine cleanup; use `.plan`
for task logs, scratch scripts and validation reports.
