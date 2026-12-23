# Build the vendored official Strata DSV41 engine without adding its flags to the NInfer build.
# Run from a Visual Studio Developer PowerShell (or a shell where cl, nvcc, cmake, and ninja resolve).
[CmdletBinding()]
param(
    [string]$BuildDirectory = (Join-Path $PSScriptRoot '..\build-strata-dsv41'),
    [string]$CudaArchitectures = '89',
    [switch]$WithTests
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$source = Join-Path $repo 'engines\strata-dsv41\engine\src\dsv41'
if (-not (Test-Path (Join-Path $source 'CMakeLists.txt'))) {
    throw "Vendored DSV41 source is missing: $source"
}
if (-not [System.IO.Path]::IsPathRooted($BuildDirectory)) {
    $BuildDirectory = Join-Path $repo $BuildDirectory
}
$build = [System.IO.Path]::GetFullPath($BuildDirectory)

$cmake = Get-Command cmake -ErrorAction SilentlyContinue
if (-not $cmake) { throw 'cmake was not found on PATH' }
if (-not (Get-Command ninja -ErrorAction SilentlyContinue)) { throw 'ninja was not found on PATH' }
if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) { throw 'nvcc was not found on PATH' }
if ($env:OS -eq 'Windows_NT' -and -not (Get-Command cl -ErrorAction SilentlyContinue)) {
    throw 'cl was not found. Run this script in a Visual Studio Developer PowerShell (x64 Native Tools).'
}

$tests = if ($WithTests) { 'ON' } else { 'OFF' }
$configure = @(
    '-S', $source,
    '-B', $build,
    '-G', 'Ninja',
    '-DCMAKE_BUILD_TYPE=Release',
    '-DSTRATA_ENABLE_CUDA=ON',
    '-DSTRATA_ENABLE_HIP=OFF',
    "-DSTRATA_BUILD_TESTS=$tests",
    '-DSTRATA_BUILD_ID=715c2c3b1',
    "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchitectures"
)

Write-Host "Configuring official Strata DSV41 for CUDA architectures $CudaArchitectures..."
& $cmake.Source @configure
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host 'Building strata-dsv41...'
& $cmake.Source --build $build --target strata-dsv41 --parallel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$exe = Join-Path $build $(if ($env:OS -eq 'Windows_NT') { 'strata-dsv41.exe' } else { 'strata-dsv41' })
Write-Host "Built: $exe"
