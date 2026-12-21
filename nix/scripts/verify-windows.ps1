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
    Invoke-Checked { cmake -S $consumer -B $build -G 'NMake Makefiles' "-DCMAKE_PREFIX_PATH=$Sdk" '-DCMAKE_CXX_COMPILER=cl.exe' -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF }
    Invoke-Checked { cmake --build $build }
    Copy-Item -LiteralPath (Join-Path $Sdk 'bin/vkwrt.dll') -Destination $build
    Invoke-Checked { ctest --test-dir $build -C Release --output-on-failure --no-tests=error }
  } finally { $env:VSLANG = $previousLanguage }
}
if ($Examples) {
  $exe = Join-Path (Resolve-Path -LiteralPath $Examples).Path 'bin/hello_world.exe'
  Push-Location $env:TEMP
  try {
    Invoke-Checked { & $exe --check-assets }
    if ($Render) { Invoke-Checked { & $exe --smoke-frames 3 } }
  } finally { Pop-Location }
}
