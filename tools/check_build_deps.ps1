# P0.7: prove the build tree can see header dependencies before trusting a rebuild.
#
# Ninja consumes the nvcc/cl depfile into `build-win/.ninja_deps` and deletes the `.d` file
# (`deps = gcc` / `deps = msvc`). So the question "does editing a header rebuild its dependents?"
# is answered by `ninja -t deps <obj>`, not by looking for `.d` files. A tree whose `.ninja_deps`
# is missing or does not list the headers keeps stale objects and links a binary built against an
# older struct layout - that is how the 35B crashed on 2026-12-06.
#
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File tools\check_build_deps.ps1 [-Object <rel path>]
param(
    [string]$Object = 'src/ops/CMakeFiles/ninfer_ops.dir/moe/kernels/cuda/groupwise_int/token_swiglu.cu.obj',
    [string]$BuildDir = 'build-win',
    [int]$MinDeps = 32
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$build = Join-Path $repo $BuildDir
if (-not (Test-Path (Join-Path $build '.ninja_deps'))) {
    throw "P0.7 FAIL: $BuildDir\.ninja_deps is missing; every object is stale-by-construction. Delete $BuildDir\**\*.obj and rebuild."
}
$out = & ninja -C $build -t deps $Object 2>&1
$text = ($out | Out-String)
if ($text -notmatch '#deps\s+(\d+)') {
    throw "P0.7 FAIL: ninja has no dependency record for $Object. The object cannot be trusted; delete it and rebuild."
}
$count = [int]$Matches[1]
if ($count -lt $MinDeps) {
    throw "P0.7 FAIL: $Object records only $count dependencies (< $MinDeps); the tree did not see its headers."
}
if ($text -notmatch '\(VALID\)') {
    throw "P0.7 FAIL: $Object's dependency record is stale ($($Matches[0])). Delete it and rebuild."
}
"P0.7 OK: $Object tracks $count dependencies (VALID) in $BuildDir\.ninja_deps"
