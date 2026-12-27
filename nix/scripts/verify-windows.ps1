param([string]$Sdk, [string]$Examples, [switch]$Render,
      [string]$ConsumerBuildRoot = $env:TEMP,
      [string]$TestBundle = $PSScriptRoot)
$ErrorActionPreference = 'Stop'
function Invoke-Checked([scriptblock]$Command) {
  & $Command
  if ($LASTEXITCODE -ne 0) { throw "Command failed with exit code $LASTEXITCODE" }
}
Invoke-Checked { ctest --test-dir $TestBundle -C Release --output-on-failure --no-tests=error }
if ($Sdk) {
  $Sdk = (Resolve-Path -LiteralPath $Sdk).Path
  $consumer = Join-Path $Sdk 'share/imvk/consumer'
  $build = Join-Path $ConsumerBuildRoot ('imvk-consumer-' + [guid]::NewGuid())
  # Run from an MSVC developer environment: the compiler must be Microsoft's cl.
  Get-Command cl.exe -ErrorAction Stop | Out-Null
  $previousLanguage = $env:VSLANG
  try {
    # CMake's include-dependency parser needs consistent MSVC diagnostics.
    $env:VSLANG = '1033'
    Invoke-Checked { cmake -S $consumer -B $build -G 'NMake Makefiles' "-DCMAKE_PREFIX_PATH=$Sdk" '-DCMAKE_C_COMPILER=cl.exe' '-DCMAKE_CXX_COMPILER=cl.exe' -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF }
    Invoke-Checked { cmake --build $build }
    Copy-Item -LiteralPath (Join-Path $Sdk 'bin/vkwrt.dll') -Destination $build
    Invoke-Checked { ctest --test-dir $build -C Release --output-on-failure --no-tests=error }
    $compilerConsumer = Join-Path $Sdk 'share/imvk/compiler-consumer'
    if (Test-Path -LiteralPath $compilerConsumer) {
      $compilerBuild = Join-Path $ConsumerBuildRoot ('imvk-compiler-consumer-' + [guid]::NewGuid())
      Invoke-Checked { cmake -S $compilerConsumer -B $compilerBuild -G 'NMake Makefiles' "-DCMAKE_PREFIX_PATH=$Sdk" '-DCMAKE_C_COMPILER=cl.exe' '-DCMAKE_CXX_COMPILER=cl.exe' -DCMAKE_BUILD_TYPE=Release -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF }
      Invoke-Checked { cmake --build $compilerBuild }
      Invoke-Checked { ctest --test-dir $compilerBuild -C Release --output-on-failure --no-tests=error }
    }
  } finally { $env:VSLANG = $previousLanguage }
}
if ($Examples) {
  $exe = Join-Path (Resolve-Path -LiteralPath $Examples).Path 'bin/graph_editor.exe'
  $previousAssets = $env:IMVK_ASSET_ROOT
  Remove-Item Env:\IMVK_ASSET_ROOT -ErrorAction SilentlyContinue
  Push-Location $ConsumerBuildRoot
  try {
    Invoke-Checked { & $exe --check-assets }
    if ($Render) {
      $renderRoot = Join-Path $ConsumerBuildRoot ('imvk-render-' + [guid]::NewGuid())
      New-Item -ItemType Directory -Path $renderRoot | Out-Null
      $metadata = Get-Content -Raw -LiteralPath (Join-Path $Examples 'share/imvk/build-info/source.json') | ConvertFrom-Json
      $arguments = if ($metadata.mlir) { '--smoke-frames 18 --smoke-editor' } else { '--smoke-frames 3' }
      $cmakeExecutable = $exe.Replace('\', '/')
      @"
add_test(imvk.packaged.render [==[$cmakeExecutable]==] $arguments)
set_tests_properties(imvk.packaged.render PROPERTIES TIMEOUT 90 LABELS "gpu;validation;display" ENVIRONMENT "VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT" FAIL_REGULAR_EXPRESSION "\\[(ERROR|WARNING)\\]")
"@ | Set-Content -LiteralPath (Join-Path $renderRoot 'CTestTestfile.cmake') -Encoding utf8
      Invoke-Checked { ctest --test-dir $renderRoot --output-on-failure --no-tests=error }
    }
  } finally { Pop-Location; $env:IMVK_ASSET_ROOT = $previousAssets }
}
