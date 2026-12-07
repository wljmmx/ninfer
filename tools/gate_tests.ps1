#requires -Version 5
<#
.SYNOPSIS
    PLE and family unit-test gate (P0.10).

.DESCRIPTION
    The three-model gate (tools/gate3.ps1) only exercises the engine binary, so a test target that
    stops compiling goes unnoticed: P2.8b's namespace rename and P10.2's geometry change broke all
    five PLE test binaries and neither the build nor gate3 said anything. This gate compiles the PLE
    test targets and the Qwen4 family test and runs them one at a time, serialising GPU use the same
    way gate3 does.

    A test that exits 0 is PASS; exit 77 is SKIP (a test that documents a missing local prerequisite);
    any other exit, or a binary that does not exist, fails the gate.

    The script refuses to start while any ninfer* process is alive for the same reason gate3 does:
    one process at a time on this box.

.PARAMETER NoBuild
    Run the already-built binaries without invoking ninja.

.PARAMETER TimeoutSec
    Per-test wall-clock limit.

.PARAMETER VcVars
    Visual Studio environment bootstrap used for the build step.

.EXAMPLE
    .\tools\gate_tests.ps1
    .\tools\gate_tests.ps1 -NoBuild
#>
param(
    [switch]$NoBuild,
    [int]$TimeoutSec = 300,
    [string]$VcVars = 'H:\vs_ide\VC\Auxiliary\Build\vcvars64.bat'
)

$ErrorActionPreference = 'Stop'
$repo   = Split-Path -Parent $PSScriptRoot
$build  = Join-Path $repo 'build-win'
$logDir = Join-Path $repo '.temp\gate-tests'
if (-not (Test-Path -LiteralPath $logDir)) { New-Item -ItemType Directory -Path $logDir | Out-Null }

# The test binaries this gate owns. Every entry is a real CTest target from
# tests/models/qwen3_8_flash/tests.cmake; keep this list in step with it.
$Tests = @(
    'ninfer_ple_disk_test',
    'ninfer_qwen3_8_flash_ple_layer_test',
    'ninfer_qwen3_8_flash_ple_block_test',
    'ninfer_qwen3_8_flash_ple_multiseq_test',
    'ninfer_qwen3_8_flash_ple_q4_row_test',
    'ninfer_qwen4_35b_family_test'
)

function Assert-Idle {
    $alive = @(Get-Process ninfer* -ErrorAction SilentlyContinue)
    if ($alive.Count -gt 0) {
        throw "REFUSE: $($alive.Count) ninfer process(es) already running: $(($alive | ForEach-Object { $_.Id }) -join ',')"
    }
}

Assert-Idle

if (-not $NoBuild) {
    if (-not (Test-Path -LiteralPath $VcVars)) {
        throw "no Visual Studio environment script: $VcVars (pass -VcVars or -NoBuild)"
    }
    $targets = ($Tests -join ' ')
    $buildLog = Join-Path $logDir 'build.log'
    Write-Host "[build] ninja -C build-win $targets" -ForegroundColor Cyan
    $buildCommand = "call `"$VcVars`" >nul 2>&1 && ninja -C `"$build`" -j16 $targets"
    cmd /c $buildCommand *> $buildLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content -LiteralPath $buildLog | Select-Object -Last 40 | ForEach-Object { Write-Host $_ }
        Write-Host 'GATE FAIL (test targets do not compile)' -ForegroundColor Red
        exit 1
    }
}

$fail = 0
$rows = @()
foreach ($test in $Tests) {
    Assert-Idle
    $exe = Join-Path $build "tests\$test.exe"
    if (-not (Test-Path -LiteralPath $exe)) {
        Write-Host ("FAIL {0}: missing {1}" -f $test, $exe) -ForegroundColor Red
        $fail++
        $rows += [pscustomobject]@{ Test = $test; Exit = 'missing'; Verdict = 'FAIL' }
        continue
    }
    $log = Join-Path $logDir ("{0}.log" -f $test)
    # Run through cmd so the test's own stderr (the [ple] lines) is data, not a PowerShell error
    # record, and $LASTEXITCODE still carries the test's exit code.
    cmd /c "`"$exe`" > `"$log`" 2>&1"
    $code = $LASTEXITCODE
    if ($code -eq 0) {
        Write-Host ("PASS {0}" -f $test) -ForegroundColor Green
        $rows += [pscustomobject]@{ Test = $test; Exit = 0; Verdict = 'PASS' }
    } elseif ($code -eq 77) {
        Write-Host ("SKIP {0}: prerequisite missing (see {1})" -f $test, $log) -ForegroundColor Yellow
        $rows += [pscustomobject]@{ Test = $test; Exit = 77; Verdict = 'SKIP' }
    } else {
        Write-Host ("FAIL {0}: exit {1} (see {2})" -f $test, $code, $log) -ForegroundColor Red
        Get-Content -LiteralPath $log | Select-Object -Last 12 | ForEach-Object { Write-Host "  $_" }
        $fail++
        $rows += [pscustomobject]@{ Test = $test; Exit = $code; Verdict = 'FAIL' }
    }
}

Write-Host ''
$rows | Format-Table -AutoSize | Out-String | Write-Host
if ($fail -gt 0) {
    Write-Host ("GATE FAIL ({0} test(s))" -f $fail) -ForegroundColor Red
    exit 1
}
Write-Host 'GATE OK (tests)' -ForegroundColor Green
exit 0
