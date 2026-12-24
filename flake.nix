{
  description = "imvk C++23 Vulkan SDK and MSVC ABI cross packages";
  inputs.self.submodules = true;
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/a349d4b3ce421fa2a68b233bf13609665ebf0884";
  inputs.vkw = {
    url = "git+https://github.com/FixPlus/vkw.git?rev=abd326e2bf37783e767713b513c90dc729f3742f&submodules=1";
    inputs.nixpkgs.follows = "nixpkgs";
  };
  inputs.glslang-src = {
    url = "github:FixPlus/glslang/310946e383036c510170fa18f11e69b5a78178de";
    flake = false;
  };
  outputs = { self, nixpkgs, vkw, glslang-src }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      each = nixpkgs.lib.genAttrs systems;
      accepted = builtins.getEnv "VKW_ACCEPT_MSVC_LICENSE" == "1";
      withWindows = system: accepted && system == "x86_64-linux";
      pkgsFor = system: import nixpkgs {
        inherit system;
        config = nixpkgs.lib.optionalAttrs (withWindows system) {
          microsoftVisualStudioLicenseAccepted = true;
          allowUnfreePredicate = pkg: builtins.elem (nixpkgs.lib.getName pkg) [ "win-sdk" "xwin-fetch-msvc" ];
        };
      };
      definitions = system:
        let
          pkgs = pkgsFor system;
          vkwNative = vkw.packages.${system}.vkw;
          glslang = pkgs.callPackage ./nix/glslang-linkage.nix { glslangSource = glslang-src; };
          nativeLit = pkgs.writeShellScriptBin "llvm-lit" ''
            exec ${pkgs.python3}/bin/python3 ${pkgs.llvmPackages_21.llvm.src}/llvm/utils/lit/lit.py "$@"
          '';
          sourceRevision = self.rev or (self.dirtyRev or "uncommitted-source");
          sdk = pkgs.callPackage ./nix/package.nix {
            vkw = vkwNative;
            vkwSource = vkw.outPath;
            glslang-linkage = glslang;
            inherit sourceRevision;
          };
          examples = sdk.override { enableExamples = true; };
          sanitizedMlir = pkgs.callPackage ./nix/llvm-mlir-sanitized.nix {
            stdenv = pkgs.llvmPackages_21.stdenv;
          };
          win = pkgs.callPackage ./nix/windows-msvc.nix {
            vkw = vkw.packages.${system}.vkw-windows-msvc;
            inherit llvmMlirWindows filecheckWindows;
            vkwSource = vkw.outPath;
            glslang-linkage = glslang;
            inherit sourceRevision;
          };
          winExamples = win.override { enableExamples = true; };
          llvmMlirWindows = pkgs.callPackage ./nix/llvm-mlir-windows-msvc.nix {
            toolchain = vkw.packages.${system}.vkw-windows-msvc.toolchain;
          };
          filecheckWindows = pkgs.callPackage ./nix/filecheck-windows-msvc.nix {
            inherit llvmMlirWindows;
            toolchain = vkw.packages.${system}.vkw-windows-msvc.toolchain;
          };
          mlirProbeWindows = pkgs.callPackage ./nix/mlir-probe-windows-msvc.nix {
            inherit llvmMlirWindows;
          };
          mlirProbeDist = pkgs.callPackage ./nix/mlir-probe-dist.nix {
            inherit llvmMlirWindows;
            probe = mlirProbeWindows;
          };
          dist = package: kind: pkgs.callPackage ./nix/dist.nix { inherit package kind; };
        in { inherit pkgs sdk examples glslang nativeLit win winExamples dist llvmMlirWindows mlirProbeWindows mlirProbeDist sanitizedMlir filecheckWindows; };
    in {
      packages = each (system:
        let d = definitions system; in {
          default = d.sdk;
          imvk = d.sdk;
          imvk-examples = d.examples;
          imvk-mlir = d.sdk.override { enableMLIR = true; };
          imvk-examples-mlir = d.examples.override { enableMLIR = true; };
          llvm-mlir-asan-ubsan = d.sanitizedMlir;
          glslang-linkage = d.glslang;
          mlir-dependency-probe = d.pkgs.callPackage ./nix/mlir-probe.nix { };
        } // nixpkgs.lib.optionalAttrs (withWindows system) {
          imvk-windows-msvc = d.win;
          imvk-examples-windows-msvc = d.winExamples;
          imvk-mlir-windows-msvc = d.win.override { enableMLIR = true; };
          imvk-examples-mlir-windows-msvc = d.winExamples.override { enableMLIR = true; };
          imvk-mlir-windows-msvc-dist = d.dist (d.win.override { enableMLIR = true; }) "sdk";
          imvk-examples-mlir-windows-msvc-dist = d.dist (d.winExamples.override { enableMLIR = true; }) "examples";
          imvk-windows-msvc-dist = d.dist d.win "sdk";
          imvk-examples-windows-msvc-dist = d.dist d.winExamples "examples";
          llvm-mlir-windows-msvc = d.llvmMlirWindows;
          mlir-dependency-probe-windows-msvc = d.mlirProbeWindows;
          mlir-dependency-probe-windows-msvc-dist = d.mlirProbeDist;
        });
      checks = each (system:
        let d = definitions system; in {
          formatting = d.pkgs.runCommand "imvk-formatting" {
            nativeBuildInputs = [ d.pkgs.python3 d.pkgs.llvmPackages_19.clang-tools ];
            src = nixpkgs.lib.fileset.toSource {
              root = ./.;
              fileset = nixpkgs.lib.fileset.unions [ ./.clang-format ./include ./lib ./tests ./benchmarks ./tools ./nix/scripts/check-format.py ];
            };
          } ''
            cp -R "$src" source
            chmod -R u+w source
            cd source
            python3 nix/scripts/check-format.py
            touch "$out"
          '';
          sdk = d.sdk;
          mlir-ir = d.sdk.override { enableMLIR = true; checkHeaders = true; };
          mlir-graph-debug = d.sdk.override {
            enableMLIR = true;
            buildType = "Debug";
            checkHeaders = true;
          };
          mlir-asan-ubsan = d.sdk.override {
            stdenv = d.pkgs.llvmPackages_21.stdenv;
            llvmPackages_21 = d.pkgs.llvmPackages_21 // {
              llvm = d.sanitizedMlir;
              mlir = d.sanitizedMlir;
            };
            llvmTools = d.pkgs.llvmPackages_21.llvm;
            enableMLIR = true;
            buildType = "Debug";
            sanitizer = "address-undefined";
            checkHeaders = true;
          };
          mlir-gpu-validation = d.sdk.override {
            enableMLIR = true;
            buildType = "Debug";
            gpuTests = true;
          };
          mlir-dependency-probe = d.pkgs.callPackage ./nix/mlir-probe.nix { };
          examples = d.examples;
          graph-debug = d.sdk.override { buildType = "Debug"; };
          asan-ubsan = d.sdk.override {
            buildType = "Debug";
            sanitizer = "address-undefined";
            checkHeaders = true;
          };
          gpu-validation = d.sdk.override { buildType = "Debug"; gpuTests = true; };
          installed-consumer = d.pkgs.callPackage ./nix/consumer.nix { package = d.sdk; };
          installed-base-consumer = d.pkgs.callPackage ./nix/consumer.nix {
            package = d.sdk.override { enableMLIR = true; checkHeaders = true; };
            baseOnly = true;
          };
          installed-mlir-aggregate-consumer = d.pkgs.callPackage ./nix/consumer.nix {
            package = d.sdk.override { enableMLIR = true; checkHeaders = true; };
          };
          installed-mlir-consumer = d.pkgs.callPackage ./nix/consumer.nix {
            package = d.sdk.override { enableMLIR = true; checkHeaders = true; };
            graphIROnly = true;
          };
          shaders = d.pkgs.callPackage ./nix/shader-check.nix {
            src = d.examples.src;
            vkw = vkw.packages.${system}.vkw;
            glslang-linkage = d.glslang;
          };
        } // nixpkgs.lib.optionalAttrs (system == "x86_64-linux") {
          cpu-tsan = d.sdk.override { buildType = "Debug"; sanitizer = "thread"; };
        } // nixpkgs.lib.optionalAttrs (withWindows system) {
          windows-msvc = d.win;
          windows-msvc-examples = d.winExamples;
          windows-msvc-sdk-dist = d.dist d.win "sdk";
          windows-msvc-examples-dist = d.dist d.winExamples "examples";
          mlir-dependency-probe-windows-msvc = d.mlirProbeWindows;
          mlir-dependency-probe-windows-msvc-dist = d.mlirProbeDist;
        });
      devShells = each (system:
        let d = definitions system; in {
          default = d.pkgs.mkShell {
            inputsFrom = [ (d.examples.override { enableMLIR = true; }) ];
            packages = [ d.pkgs.llvmPackages_19.clang-tools d.pkgs.git d.nativeLit ];
            IMVK_GLSLANG_VALIDATOR = "${d.glslang}/bin/glslangValidator";
          };
        } // nixpkgs.lib.optionalAttrs (withWindows system) {
          windows-msvc = d.pkgs.mkShell {
            inputsFrom = [ (d.winExamples.override { enableMLIR = true; }) ];
            IMVK_GLSLANG_VALIDATOR = "${d.glslang}/bin/glslangValidator";
            IMVK_MSVC_TOOLCHAIN = d.win.toolchain;
            IMVK_MSVC_CMAKE_FLAGS = (d.winExamples.override { enableMLIR = true; }).cmakeArguments;
          };
        });
    };
}
