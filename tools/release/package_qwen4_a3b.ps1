# Assemble the Qwen4-35B-A3B (A3B) delivery folder beside the 27B product release.
#
#   powershell -File tools\release\package_qwen4_a3b.ps1            
#   powershell -File tools\release\package_qwen4_a3b.ps1 -Root <dir> -WithChecksums
#   powershell -File tools\release\package_qwen4_a3b.ps1 -Root <dir> -WithChecksums
#
# The folder holds the three programs an operator runs, the release notes snapshot and a manifest.
# The model artifacts themselves (tens of GiB) stay where they are: the manifest names them, records
# their size, and (with -WithChecksums) their SHA256, so a delivery is reproducible without copying
# the weights twice on the same drive.
param(
    [string]$Root = 'R:\ninfer-release',
    [string]$Repo = '',
    [string]$Build = '',
    [switch]$WithChecksums,
    [string]$PrecisionArtifact = 'R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer',
    [string]$NativeArtifact = 'R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer',
    [string]$E2Artifact = 'R:\model\qwen4_35b_a3b_e2\qwen4_35b_a3b_e2.ninfer',
    [string]$LoopAdapter = 'R:\model\qwen4_35b_a3b\looped\Qwen4-35B-A3B-Loop.safetensors'
)
$ErrorActionPreference = 'Stop'
function Write-NoBom([string]$path, [string]$text) {
    [System.IO.File]::WriteAllText($path, $text, (New-Object System.Text.UTF8Encoding($false)))
}
if (-not $Repo) {
    $here = Split-Path -Parent $MyInvocation.MyCommand.Path
    $Repo = (Resolve-Path (Join-Path $here '..\..')).Path
}
if (-not $Build) { $Build = Join-Path $Repo 'build-win' }

# A stale executable is worse than no release: refuse when any source file is newer than ninfer.exe.
$exe = Join-Path $Build 'apps\ninfer.exe'
if (-not (Test-Path $exe)) { throw "missing build output: $exe" }
$exeTime = (Get-Item $exe).LastWriteTimeUtc
$newest = Get-ChildItem (Join-Path $Repo 'src') -Recurse -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Extension -in '.cpp', '.cu', '.cuh', '.h', '.hpp' } |
    Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
if ($newest -and $newest.LastWriteTimeUtc -gt $exeTime) {
    throw "build is older than $($newest.FullName); rebuild before packaging"
}

$programs = @('ninfer.exe', 'ninfer-serve.exe', 'ninfer_bench.exe')

if (-not (Test-Path $Root)) { New-Item -ItemType Directory -Path $Root | Out-Null }
foreach ($name in $programs) {
    $candidates = @(
        (Join-Path $Build ("apps\" + $name)),
        (Join-Path $Build ("bench\" + $name)),
        (Join-Path $Build ("apps\" + ($name -replace '_', '-'))),
        (Join-Path $Build ("bench\" + ($name -replace '_', '-')))
    )
    $source = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $source) { throw "cannot locate $name under $Build" }
    # Keep each program's own file name: ninfer_bench.exe is what the harness calls.
    Copy-Item $source (Join-Path $Root (Split-Path -Leaf $source)) -Force
}

# The release notes are the verified snapshot, not a fresh measurement: packaging never measures.
$docs = Join-Path $Root 'docs'
if (-not (Test-Path $docs)) { New-Item -ItemType Directory -Path $docs | Out-Null }
$bench = Join-Path $Repo 'docs\maintainer\canonical-benchmark.md'
if (Test-Path $bench) { Copy-Item $bench (Join-Path $docs 'canonical-benchmark.md') -Force }
$releaseNotes = Join-Path $Repo 'docs\maintainer\qwen4-a3b-release-notes.md'
if (Test-Path $releaseNotes) { Copy-Item $releaseNotes (Join-Path $docs 'release-notes.md') -Force }

# The web console is part of the delivery: the frontend page, its same-origin proxy and the launcher.
# It is served by the packaged python proxy (tools\console equivalent) and talks to the packaged
# ninfer-serve through the engine URL on the console command line (default http://127.0.0.1:11438).
$consoleSrc = Join-Path $Repo 'tools\console'
$consoleDst = Join-Path $Root 'console'
if (Test-Path $consoleSrc) {
    if (-not (Test-Path $consoleDst)) { New-Item -ItemType Directory -Path $consoleDst | Out-Null }
    foreach ($name in @('console.html', 'lmcache_console.py', 'console.cmd', 'start_lmcache.cmd', 'l3_lmcache.sh', 'README.md')) {
        $from = Join-Path $consoleSrc $name
        if (Test-Path $from) { Copy-Item $from (Join-Path $consoleDst $name) -Force }
    }
} else {
    Write-Warning "console sources not found at $consoleSrc; the package will not contain the web console"
}

# The programs load the product's runtime DLLs (codec/curl/zmq/JPEG/... ) from their own folder, so a
# package without them starts with STATUS_DLL_NOT_FOUND. Copy every runtime the build placed next to
# the programs; duplicates by name take the first occurrence.
$dllDirs = @((Join-Path $Build 'apps'), (Join-Path $Build 'bench')) | Where-Object { Test-Path $_ }
$copiedDlls = @{}
foreach ($dir in $dllDirs) {
    Get-ChildItem $dir -Filter '*.dll' -File -ErrorAction SilentlyContinue | ForEach-Object {
        if ($copiedDlls.ContainsKey($_.Name)) { return }
        Copy-Item $_.FullName (Join-Path $Root $_.Name) -Force
        $copiedDlls[$_.Name] = $_.Length
    }
}
if ($copiedDlls.Count -eq 0) { throw "no runtime DLLs found next to the build programs" }

function Get-Sha([string]$path) {
    if (-not (Test-Path $path)) { return $null }
    return (Get-FileHash -Algorithm SHA256 -Path $path).Hash.ToLowerInvariant()
}
# The files a v3 artifact actually spans are listed in its directory JSON; the entry is files[0]
# (`path` null = the entry itself) and every continuation is a sibling named by its own `path`.
# Globbing `<entry>.part-*` is wrong: a directory may carry a stale same-prefix part the artifact
# does not reference (qwen4_35b_a3b.ninfer.part-0001 next to the referenced
# qwen4_35b_a3b_v2.ninfer.part-0001), and shipping that file would not reproduce the artifact.
function Get-ArtifactFiles([string]$path) {
    $files = @()
    if (-not (Test-Path $path)) { return $files }
    if (-not $path.EndsWith('.ninfer', [System.StringComparison]::OrdinalIgnoreCase)) {
        return @($path)
    }
    $stream = [System.IO.File]::OpenRead($path)
    try {
        $reader = New-Object System.IO.BinaryReader($stream)
        $magic = $reader.ReadBytes(8)
        if ([System.Text.Encoding]::ASCII.GetString($magic, 0, 6) -ne 'NINFER') {
            throw "$path is not a v3 .ninfer entry"
        }
        $jsonBytes = [int64]$reader.ReadUInt64()
        [void]$reader.ReadBytes(16)
        $raw = $reader.ReadBytes([int]$jsonBytes)
        $directory = [System.Text.Encoding]::UTF8.GetString($raw) | ConvertFrom-Json
        $parent = Split-Path -Parent $path
        foreach ($record in $directory.files) {
            if ($record.path) { $files += (Join-Path $parent $record.path) } else { $files = @($path) + $files }
        }
    } finally {
        $stream.Dispose()
    }
    return $files
}

$artifacts = @(
    @{ role = 'precision'; path = $PrecisionArtifact },
    @{ role = 'q4native';  path = $NativeArtifact },
    @{ role = 'e2';        path = $E2Artifact },
    @{ role = 'loop_adapter'; path = $LoopAdapter }
)
$entries = @()
foreach ($a in $artifacts) {
    # A v3 artifact may span sibling part files (qwen4_35b_a3b.ninfer + .part-0001): every
    # part is named in the manifest so a copy of the folder is a complete artifact.
    $files = @(Get-ArtifactFiles $a.path)
    $entry = [ordered]@{ role = $a.role; path = $a.path; exists = ($files.Count -gt 0) }
    if ($entry.exists) {
        if ($files.Count -eq 1) {
            $entry.bytes = (Get-Item $files[0]).Length
            if ($WithChecksums) { $entry.sha256 = Get-Sha $files[0] }
        } else {
            $parts = @()
            $total = 0
            foreach ($f in $files) {
                $part = [ordered]@{ path = $f; bytes = (Get-Item $f).Length }
                $total += $part.bytes
                if ($WithChecksums) { $part.sha256 = Get-Sha $f }
                $parts += ,$part
            }
            $entry.bytes = $total
            $entry.files = $parts
        }
    }
    $entries += ,$entry
}
$manifest = [ordered]@{
    product   = 'ninfer (Strata port, Qwen4-35B-A3B)'
    target    = 'Windows x86_64, CUDA sm_89 (RTX 4090 24 GB)'
    builtUtc  = $exeTime.ToString('o')
    programs  = $programs
    runtimeDlls = @($copiedDlls.Keys | Sort-Object)
    artifacts = $entries
    console   = @('console.html', 'lmcache_console.py', 'console.cmd', 'start_lmcache.cmd', 'l3_lmcache.sh', 'README.md')

    notes     = @(
        'no environment variables are needed for the default paths',
        'loop: the adapter is opt-in at startup (NINFER_LOOP_ADAPTER); runtime depth switches through POST /control/loop',
        'the canonical benchmark snapshot in docs/ states which goals are met; numbers are warm-bench medians'
    )
}
Write-NoBom (Join-Path $Root 'manifest.json') ($manifest | ConvertTo-Json -Depth 6)
Write-Host ("packaged: {0}" -f $Root)
Write-Host ("  programs: {0}" -f ($programs -join ', '))
foreach ($e in $entries) { Write-Host ("  {0}: {1}" -f $e.role, $e.path) }
