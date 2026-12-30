# Developer checks

## Runtime ownership and exception safety

Engine recording, submission, resource reconstruction and retirement are
performance critical. Avoid extra heap allocations, callback copies, reference
counting, locks and repeated analysis on these paths. IR compilation and tools
have different latency requirements. Use the existing [benchmarks](performance.md)
to justify performance claims, and keep added bookkeeping out of recording when
possible. Profiling-disabled recording must not copy stage-name strings.

Prefer values or unique ownership with scoped borrowing, including in tests.
Only use `shared_ptr` for genuinely independent shared owners and document the
reason. Frame-bounded state belongs in the existing `FONode` / `Ref` / `FOUses`
graph and engine garbage collector; do not implement another frame-retention
mechanism. The [lifetime contract](lifetimes.md) specifies engine-thread handles,
collector-thread payload destruction, external borrowing and shutdown order.

Preserve exception safety and neutrality: RAII cleans up failed operations, and
exceptions from callbacks, allocation and dependencies propagate with their
original type and payload. Catch only a specific exception owned by the
operation that the current scope can handle. Do not translate arbitrary
`std::exception` failures into graph errors. Context may be added to the
library's own `RuntimeError`; failed stage statistics retain provenance
even when a foreign exception passes through unchanged.
Catch `RuntimeError` by mutable reference, attach missing context with
its public `attachContext` method, and rethrow with `throw;`. Preserve the dynamic
type, message and existing provenance without copying the exception. Callers
sharing an exception object must serialize context attachment.
Prefer public interfaces over friend classes/functions; use friendship only
when genuinely necessary.
Workload records clone a callable before constructing its factory variant, so
throwing user copy constructors unwind through fully formed local values. Record
copy assignment commits only after both the contract and callable are copied.

Use `boost::scope::scope_exit` for unconditional finalization and
`boost::scope::scope_fail` for rollback instead of cleanup catch/rethrow blocks.
Guard callbacks must not throw or allocate during unwinding. Prepare storage
before starting work; in particular, reserve statistics capacity before calling
user code. Exercise cancellation, retry and exact exception propagation in
tests, including nonstandard exceptions and `std::bad_alloc`.
Runtime statistics reuse two fixed buffers. The allocation regression executable counts ordinary C++ `new`/`new[]`
allocations only during warmed,
metadata-only recording, including failure finalization, on its recording
thread. It excludes submission, driver setup and GPU command bookkeeping; it
does not assert that arbitrary user workloads or drivers allocate nothing.

Swapchain acquisition recovery deliberately preserves an `exception_ptr`,
consumes the acquired semaphore/image with a recovery submission, and rethrows
the original exception. Keep that exception-neutral recovery intact. Terminal
application reporting can handle otherwise fatal failures; reusable library
and resource helpers must not swallow them.

Normal SDK builds do not enable developer instrumentation. Tests require an
installed GTest package, or an offline source tree passed as
`IMVK_GOOGLETEST_SOURCE_DIR`. No configure/build step downloads GoogleTest.

The locked native Nix checks provide separate ASan/UBSan and TSan builds:

```sh
nix build .#checks.x86_64-linux.asan-ubsan --no-link -L
nix build .#checks.x86_64-linux.cpu-tsan --no-link -L
```

ASan/UBSan runs CPU tests and compiles every public header in its own translation
unit, plus template probes for argument-taking per-thread storage, move-only
values and cache insertion. TSan runs the tests labelled
`concurrency`; GPU/driver code is deliberately kept in its separate validation
lane. The TSan flake check is provided on x86-64 Linux. Native AArch64 has the
ASan/UBSan/header check. Runtime availability depends on the host's supported
sanitizer toolchain and address-space environment.

The equivalent CMake configuration in a native dependency shell is:

```sh
cmake -S . -B .plan/asan -G Ninja -DCMAKE_BUILD_TYPE=Debug \
  -DBUILD_TESTING=ON -DIMVK_BUILD_TOOLS=OFF -DIMVK_BUILD_SHADERS=OFF \
  -DIMVK_SANITIZER=address-undefined -DIMVK_CHECK_PUBLIC_HEADERS=ON
cmake --build .plan/asan --parallel
ctest --test-dir .plan/asan -L cpu --output-on-failure --no-tests=error
```

Supported IMVK_SANITIZER values are `none`, `address`, `undefined`,
`address-undefined`, and `thread`. Use separate build directories for ASan and
TSan. GNU/Clang sanitizer flags apply to first-party targets and tests; dependencies
and installed consumer flags are not globally replaced. The Nix ASan/UBSan
lane uses matching Clang-instrumented LLVM/MLIR libraries; a mixed sanitized and
unsanitized MLIR allocator closure is not a supported sanitizer configuration. Instrumented SDK builds
are for development rather than distribution.

For MSVC use `address` with a single-configuration RelWithDebInfo build and
matching Release-runtime dependencies. ASan conflicts with MSVC `/RTC` runtime
checks; a Debug configuration must explicitly omit `/RTC` while preserving the
normal `/EHsc` flag. UBSan and TSan require a supported Linux compiler. A plain
`IMVK_CHECK_PUBLIC_HEADERS=ON` Debug build is also supported on MSVC.

The runtime Vulkan lane uses `IMVK_BUILD_GPU_TESTS=ON`, labels `gpu;validation`,
bounded CTest timeouts, and synchronization validation. It asserts buffer/image
contents and cleanup behavior, not only process exit. See the [runtime support
and ownership contract](lifetimes.md) for GPU prerequisites and shutdown order.

When tools and `IMVK_BUILD_GPU_TESTS` are both enabled, the additional
`imvk_presentation_tests` target requires a display as well as a Vulkan driver.
Run it with `ctest --test-dir <build> -L presentation --output-on-failure`.
It checks empty and cancelled first frames and swapchain recreation under
validation. Headless GPU runs can exclude this lane with `-LE presentation`.
Swapchain layout initialization is submitted only after acquisition and waits
on the acquisition semaphore; unused images are left with the presentation
engine until acquired.

## Native presets

With dependencies discoverable in `CMAKE_PREFIX_PATH` (or `vkw_DIR`, Boost paths
LLVM/MLIR 21.1.8, matching native TableGen tools,
FileCheck/lit, and an installed GTest package), the SDK path is:

```sh
cmake --preset sdk-debug
cmake --build --preset sdk-debug
ctest --preset sdk-debug
```

`sdk-release` uses Release. `headers` compiles isolated headers, `gpu` enables
Vulkan result/validation tests, `asan` and `tsan` select Linux instrumentation,
and `msvc-asan` uses MSVC RelWithDebInfo with the Release runtime. Configure,
build and test presets share their name. These SDK/check presets write under
ignored `.plan/build`; the Windows IDE presets below use persistent `.ideenv/build`.
Put local dependency paths in an ignored CMakeUserPresets.json
or pass cache options on the configure command. No preset downloads dependencies.

For an offline GTest checkout pass `-DIMVK_GOOGLETEST_SOURCE_DIR=/path/to/source`.
The GPU preset requires a Vulkan 1.3 device and validation layers; the Linux Nix
GPU check supplies a pinned test-only Mesa ICD. Examples and tests default off
when imvk is added as a subdirectory, unless the parent explicitly chooses them.
The SDK/check presets enable tests and disable tools/shaders; `tools-*` and
`windows-msvc-*` also build the graph editor and its shaders.

## VS Code on Windows (Visual Studio 2022 x64)

Open the checkout in native Windows VS Code with the recommended CMake Tools
and C/C++ extensions. The workspace enables presets, obtains the Visual Studio
developer environment, and uses CMake Tools as the IntelliSense configuration
provider. The `windows-msvc-debug` and `windows-msvc-release` presets use Ninja
with the VS 2022 v143 compiler, x64 host tools and an x64 target. CMake Tools
uses the `vsInstanceVersion: 17` vendor setting to select VS 2022; use a current
extension supporting that setting. See the
[CMake Tools preset documentation](https://github.com/microsoft/vscode-cmake-tools/blob/main/docs/cmake-presets.md).

Keep machine-specific paths in the ignored `CMakeUserPresets.json`. For a new
checkout, copy the [Windows dependency template](../cmake/CMakeUserPresets.windows.example.json)
to that file. Its defaults use the ignored **persistent IDE workspace**
`.ideenv/`; install or copy dependencies there, or adjust the paths to other
persistent installations. Existing local presets can instead inherit
`windows-msvc-debug` or `windows-msvc-release`. Supply:

- Separate Debug `/MDd` and Release `/MD` vkw, LLVM/MLIR and GLFW installations.
  LLVM/MLIR must be 21.1.8 with RTTI ON and LLVM EH OFF. The presets select the
  corresponding CRT without replacing CMake's default exception-handling flags.
- Boost 1.91 headers, GLM, Vulkan SDK headers including
  `vulkan/vk_enum_string_helper.h`, and Python 3 on `PATH`.
- An offline GoogleTest source checkout (built with each configuration's CRT),
  or matching installed GTest packages if `IMVK_GOOGLETEST_SOURCE_DIR` is removed.
- Windows executables for LLVM/MLIR 21.1.8 TableGen and FileCheck, an offline
  `llvm/utils/lit` tree, and the pinned linkage-enabled FixPlus glslang compiler.
  Release host tools can generate code for either target configuration.

The dependency template puts the selected vkw `bin` directory on the preset's
`PATH`, so CTest and CMake Tools' Run/Debug find the matching `vkwrt.dll`.
Windows builds also copy the graph editor's runtime DLL dependencies beside
`graph_editor.exe` after linking, using the selected configuration's imported
targets. Direct launches therefore use the matching `vkwrt.dll` even when an
older installation is on the system `PATH`. Loading an older runtime can leave
`OpCapability Linkage` in linked shaders and fail Vulkan validation.
Reserve `.ideenv/` for IDE development state. Use `deps/` for installed Debug
and Release libraries/headers, `tools/` for native helper executables and the
offline lit runtime, and `src/` for any dependency sources needed by the IDE
build (such as GoogleTest). System-wide installations may remain outside this
directory. This workspace is persistent: routine `.plan` cleanup must not remove
it, and an IDE setup must not reference dependencies or tools inside `.plan`.
Keep task logs, scratch scripts and validation reports in temporary `.plan/`.

IDE build trees, compilation databases and generated shader/demo assets are separate
under `.ideenv/build/<preset>`. Each preset sets the development asset root to
its own generated data, so the editor can run from VS Code without installing.
Reconfigure after migrating an existing `.plan` setup; CMake/Ninja build trees
contain absolute paths and should be regenerated in the new location. Installed
dependency exports must also refer to persistent paths.

Choose **CMake: Select Configure Preset** and select `local-msvc-debug` or
`local-msvc-release`, then select the same-named build and test presets. Run
**CMake: Configure**, then **CMake: Build** (also the default Ctrl+Shift+B task).
Choose `graph_editor` with **CMake: Set Launch/Debug Target**, then use
**CMake: Debug** or **CMake: Run Without Debugging**. Tests are available through
CMake Tools' Test Explorer and the **CMake: test selected preset** task.

First-party headers are listed on their owning CMake targets so opening a header
directly still obtains the target's include paths, defines and C++23 mode.
Keep those source lists current when adding headers. The workspace also sets
C++23 as the IntelliSense fallback and clears global `cmake.configureArgs`
overrides so legacy dependency arguments do not replace preset paths.
After changing target membership or presets, run **CMake: Configure**.
**C/C++: Log Diagnostics** should show the target configuration for an open
project header, including the selected dependency prefix and C++23 rather than
the default standalone C++17 configuration.
See [CMake Tools' IntelliSense troubleshooting](https://github.com/microsoft/vscode-cmake-tools/blob/main/docs/troubleshoot.md).

From an **x64 Native Tools Command Prompt for VS 2022**, the same workflow is:

```bat
chcp 65001
cmake --preset local-msvc-debug
cmake --build --preset local-msvc-debug --parallel
ctest --preset local-msvc-debug
```

Use `local-msvc-release` for Release. CMake CLI does not initialize the developer
environment for Ninja; VS Code's CMake Tools extension does. The presets set
`VSLANG=1033` for reliable MSVC include-dependency detection on localized Windows.

Nix remains the pinned Linux/WSL and Windows cross-package workflow. Its
Windows packages provide Release `/MD` target libraries and Linux host tools;
a native Windows Debug build needs its own `/MDd` libraries and runnable Windows
generators. Presets only locate installed dependencies and do not download them
or invoke Nix. See [MLIR setup](mlir.md) and [the build guide](../AGENTS.MD) for
the pinned revisions and native dependency requirements.

## Native Linux graph editor launcher

The default Nix development shell provides `graph-editor` for the local Debug
tools preset:

```sh
nix develop
cmake --preset tools-debug
cmake --build --preset tools-debug
graph-editor
```

The launcher finds the checkout from the current directory (including
subdirectories) and runs
`.plan/build/tools-debug/tools/graph_editor/graph_editor`. For another build,
or when launching from an IDE outside the checkout, set an executable path:

```sh
IMVK_GRAPH_EDITOR_BIN="$PWD/.plan/build/tools-release/tools/graph_editor/graph_editor" \
  graph-editor --check-assets
```

For executables in the standard CMake `tools/graph_editor` directory, the local
launcher selects generated assets from that build's `share/imvk` directory.
Set `IMVK_ASSET_ROOT` explicitly to use a different data root.

To build and run the installed native tools instead, use:

```sh
nix run .#graph-editor -- --check-assets
nix run .#graph-editor
```

The packaged launcher uses installed assets and ignores
`IMVK_GRAPH_EDITOR_BIN`. Both launchers forward all application arguments and
exit status. They use the configured system driver on NixOS and the pinned
nixGL Mesa Vulkan wrapper on other Linux distributions, including Ubuntu with
Intel/Mesa. The wrapper uses the same Nixpkgs as imvk, with 64-bit drivers for
the supported native systems. Driver variables are scoped to the launched
process; entering the shell does not change Vulkan settings for other tools.

`IMVK_VULKAN_WRAPPER=mesa` explicitly selects the Mesa wrapper, while `native`
uses the existing runtime environment. For another driver setup, set it to a
wrapper executable path (one executable, without embedded arguments). For
example, a proprietary NVIDIA setup needs a matching NVIDIA wrapper rather
than the default Mesa setup. Explicit driver selections such as
`VK_DRIVER_FILES` remain in effect; the launcher does not force a software GPU.
Rendering still requires suitable hardware/driver features and a display.

These are native Linux launchers. The `windows-msvc` shell, Windows SDK/tools
packages and portable archives retain their separate toolchain and runtime
setup; they do not include nixGL or a Linux launcher.

## Graph editor lighting and bloom

The starter graph renders a scene-fitted 2048 x 2048 directional shadow map
before the HDR scene. The **directional light** window in the editor controls
the light, enables shadows, and adjusts depth bias and normal bias (in shadow
texels). Select the `shadow` preview output to inspect its depth map. Opaque
and alpha-masked glTF geometry and the gallery display cast shadows;
alpha-blended materials receive shadows but do not cast translucent shadows.
The single map fits the loaded scene, so very large scenes may need cascades
for higher local resolution.

Bloom follows the threshold-free Supercraft prefilter/downsample and tent
upsample design. Four downsample passes reach 1/16 resolution, then four
upsample passes produce a full-resolution bloom image. The prefilter is the
first downsample pass. Four accumulated levels are normalized before adding
8% bloom to linear HDR lighting and applying exposure and a filmic tone map.
Upsampling updates the existing 1/8, 1/4, and 1/2 downsample images in place;
only the final full-resolution resolve needs another image. The bloom chain
therefore uses five image storages, while keeping the original HDR image intact.
Each level has an editor label; the `bloom` output previews the final glow.
Extents clamp to one pixel, including for tiny or odd-sized windows.

With tools, shaders, and `IMVK_BUILD_GPU_TESTS=ON`, the `imvk.gpu.Bloom` test
checks HDR radiance through the actual eight-pass chain across dynamic odd and
1 x 1 sizes. The existing editor smoke also rotates the light, toggles shadows,
resizes the window, recompiles the graph, and switches the F1 view under
synchronization validation.

## Warnings and formatting

`-DIMVK_DEVELOPER_WARNINGS=ON` applies `/W4 /permissive-` on MSVC or
`-Wall -Wextra -Wpedantic` on GCC/Clang to first-party targets only. These flags
are opt-in, are not exported to consumers and do not make dependency warnings
fatal. Legacy unused-parameter/conversion warnings may remain.

Formatting is pinned to clang-format **19.1.7** from the locked Nixpkgs
`llvmPackages_19.clang-tools`. In `nix develop` run:

```sh
python3 nix/scripts/check-format.py
python3 nix/scripts/check-format.py --write
```

The `formatting` flake check verifies first-party include/lib/tests/benchmarks/tools sources and
rejects a different formatter version. It excludes third-party sources.

The [MLIR compiler](mlir.md) provides dialect tests, an offline lit/FileCheck
suite, generated-public-header checks, and compiler-only installed consumers.
