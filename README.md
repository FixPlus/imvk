# imvk

`imvk` is a modular C++23 Vulkan rendering library built on
[vkw](https://github.com/FixPlus/vkw). It provides core rendering infrastructure,
graphics and copy operations, and graph-based workflows, with a GLFW/Dear ImGui
example application.

## Compute support

`graph::ComputePass` is implemented through the graphics-backed materialization
backend. The reserved `imvk::ComputeEngine` is unavailable: its constructor is
deleted and `ComputeEngine::available` is false. There is no dedicated compute
component target or standalone compute-queue dispatch API.

## Build

Use Nix 2.27+ with `nix-command` and `flakes` enabled on Linux or WSL:

```sh
git clone --recurse-submodules https://github.com/FixPlus/imvk.git
cd imvk
nix build .#imvk
```

Build and run the example (requires a Vulkan 1.3 driver and display):

```sh
nix build .#imvk-examples --out-link result-examples
./result-examples/bin/hello_world
```

For Windows x64 archives, run in Linux/WSL after accepting the Microsoft SDK terms:

```sh
VKW_ACCEPT_MSVC_LICENSE=1 nix build --impure \
  .#imvk-windows-msvc-dist .#imvk-examples-windows-msvc-dist
```

See [AGENTS.MD](AGENTS.MD) for development, CMake, configuration, and validation
instructions.

## License

[MIT](LICENSE). Bundled dependencies retain their own licenses.
