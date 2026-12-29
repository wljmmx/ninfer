#requires -Version 5
<#
.SYNOPSIS
    Three-model decode gate for the qwen4exp campaign (P0.3).

.DESCRIPTION
    Runs one command per model over the same seam: a short prompt with
    --print-token-ids, compared **token by token** against the frozen sequence,
    plus the decode speed line for the record.

    Models:
      qwen4exp   R:\model\qwen3_8_flash_next_iq3xxs\qwen3_8_flash_next_iq3xxs_v7.ninfer   (24 ids, fp8 KV)
      moe35b     R:\model\qwen3_6_35b_a3b\qwen3_6_35b_a3b.ninfer (16 ids, bf16 KV)
      dense27b   R:\model\qwen3_8_27b_v3\qwen3_8_27b_v3_gguf.ninfer (16 ids, fp8 KV)

    With -Ppl it also re-runs the qwen4exp perplexity gate and checks both the
    PPL number and the sha256 of the token-logprob dump.

    The script refuses to start while any ninfer* process is alive: the box can
    only hold one 32 GiB pinned host arena, and two overlapping runs is exactly
    how the 2026-12-06 hang happened.

.PARAMETER Model
    all | qwen4exp | moe35b | dense27b

.PARAMETER Record
    Print each model's id sequence instead of comparing it. Use this to freeze a
    new expectation after an intentional change; paste the values into $Models.

.PARAMETER Ppl
    Also run the qwen4exp perplexity + dump gate.

.EXAMPLE
    .\tools\gate3.ps1 -Model all
    .\tools\gate3.ps1 -Model moe35b -Record
#>
param(
    [ValidateSet('all', 'qwen4exp', 'moe35b', 'dense27b')]
    [string]$Model = 'all',
    [switch]$Record,
    [switch]$Ppl,
    [int]$TimeoutSec = 300
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$exe  = Join-Path $repo 'build-win\apps\ninfer.exe'
$pplExe  = Join-Path $repo 'build-win\apps\ninfer-perplexity.exe'
$out  = Join-Path $repo '.temp\gate3'
if (-not (Test-Path -LiteralPath $out)) { New-Item -ItemType Directory -Path $out | Out-Null }

# ---------------------------------------------------------------------------
# Frozen expectations. Empty Expect + no -Record is a FAIL, never a skip.
# ---------------------------------------------------------------------------
$gate_env = 'NINFER_UPLOAD_TURNS=8;NINFER_UPLOAD_STAGE=1;NINFER_EXPERT_LAYER_WINDOW=1;NINFER_MOE_ROW_BLOCK=64;NINFER_BUDGET_EXPERT_MB=15000'

$Models = [ordered]@{
    qwen4exp = @{
        Tag      = 'qwen4exp'
        Artifact = 'R:\model\qwen3_8_flash_next_iq3xxs\qwen3_8_flash_next_iq3xxs_v7.ninfer'
        Args     = '--prompt "The capital of France is" --max-new 24 --greedy --kv-dtype fp8 --max-context 2048 --print-token-ids'
        Env      = $gate_env + ';NINFER_LOOP_ADAPTER='
        Expect   = '1596 1144 4087 1156 579 4145 9463 25 328 760 6511 314 9338 369 3158 14235 1534 61446 13 28320 874 7920 4562 13'
    }
    moe35b = @{
        Tag      = 'moe35b'
        Artifact = 'R:\model\qwen3_6_35b_a3b\qwen3_6_35b_a3b.ninfer'
        Args     = '--prompt "The capital of France is" --max-new 16 --greedy --kv-dtype bf16 --max-context 512 --print-token-ids'
        # No pool override on purpose: pinning the pool to 19456 MiB needs ~19 GiB
        # of device memory *and* the 32 GiB host arena in the same process, which is
        # how the box ran out of commit headroom. Ids are the gate here; the speed
        # column is informational and is only comparable between runs that used the
        # same pool (see docs/performance/rtx-4090-sm89-baseline-35b-a3b.md).
        Env      = ''
        Expect   = '8160 579 264 7047 1817 25 271 16 13 220 2972 2014 53983 2570 5396 64700'
    }
    dense27b = @{
        Tag      = 'dense27b'
        Artifact = 'R:\model\qwen3_8_27b_v3\qwen3_8_27b_v3_gguf.ninfer'
        Args     = '--prompt "The capital of France is" --max-new 16 --greedy --kv-dtype fp8 --max-context 2048 --print-token-ids'
        Env      = ''
        Expect   = '1421 16561 25 328 760 6511 314 9338 369 3158 8722 57879 3296 13 14235 4087'
    }
}

$PplGate = @{
    Artifact = 'R:\model\qwen3_8_flash_next_iq3xxs\qwen3_8_flash_next_iq3xxs_v7.ninfer'
    Text     = 'D:\ninfer-rtx4090\n4_q1.txt'
    Expect   = 1.17145
    Sha256   = '47ec4fef6fd84676'
    Env      = 'NINFER_BUDGET_EXPERT_MB=15000'
}

# ---------------------------------------------------------------------------
function Split-ArgLine([string]$line) {
    $argv = @(); $sb = New-Object System.Text.StringBuilder; $q = $false
    foreach ($ch in $line.ToCharArray()) {
        if ($ch -eq '"') { $q = -not $q; continue }
        if (-not $q -and [char]::IsWhiteSpace($ch)) {
            if ($sb.Length -gt 0) { $argv += $sb.ToString(); [void]$sb.Clear() }
            continue
        }
        [void]$sb.Append($ch)
    }
    if ($sb.Length -gt 0) { $argv += $sb.ToString() }
    return $argv
}

function Assert-Idle {
    $alive = @(Get-Process ninfer* -ErrorAction SilentlyContinue)
    if ($alive.Count -gt 0) {
        throw "REFUSE: $($alive.Count) ninfer process(es) already running: $(($alive | ForEach-Object { $_.Id }) -join ',')"
    }
}

function Invoke-Engine([string]$exePath, [string[]]$argv, [string]$envSpec, [string]$logPath, [int]$Timeout) {
    $pairs = @()
    if ($envSpec.Trim().Length -gt 0) {
        foreach ($p in $envSpec.Split(';')) { if ($p.Trim().Length -gt 0) { $pairs += $p.Trim() } }
    }
    $job = Start-Job -ScriptBlock {
        param($exePath, $argv, $pairs)
        foreach ($p in $pairs) { $kv = $p.Split('=', 2); Set-Item -Path ('Env:' + $kv[0]) -Value $kv[1] }
        Set-Location (Split-Path (Split-Path $exePath))
        & $exePath @argv 2>&1 | ForEach-Object { $_.ToString() }
        'EXITCODE=' + $LASTEXITCODE
    } -ArgumentList $exePath, $argv, $pairs

    $finished = Wait-Job $job -Timeout $Timeout
    if (-not $finished) {
        Stop-Job $job -ErrorAction SilentlyContinue
        Get-Process ninfer* -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
        Remove-Job $job -Force -ErrorAction SilentlyContinue
        throw "TIMEOUT after ${Timeout}s: $logPath"
    }
    $text = (@(Receive-Job $job) -join "`n")
    Remove-Job $job -Force -ErrorAction SilentlyContinue
    Set-Content -LiteralPath $logPath -Value $text -Encoding utf8
    return $text
}

function Get-Ids([string]$text) {
    $m = [regex]::Match($text, 'generated ids\s+([0-9 ]+)')
    if (-not $m.Success) { return '' }
    return ($m.Groups[1].Value.Trim() -replace '\s+', ' ')
}

function Get-Speed([string]$text) {
    $m = [regex]::Match($text, 'decode speed\s+([0-9.]+)')
    if ($m.Success) { return $m.Groups[1].Value }
    return '?'
}

# ---------------------------------------------------------------------------
Assert-Idle
if (-not (Test-Path -LiteralPath $exe)) { throw "no engine binary: $exe" }

$selected = if ($Model -eq 'all') { @('qwen4exp', 'moe35b', 'dense27b') } else { @($Model) }
$fail = 0
$rows = @()

foreach ($name in $selected) {
    $spec = $Models[$name]
    if (-not (Test-Path -LiteralPath $spec.Artifact)) {
        Write-Host ("FAIL {0}: artifact missing: {1}" -f $name, $spec.Artifact) -ForegroundColor Red
        $fail++; continue
    }
    Assert-Idle
    $argv = @($spec.Artifact) + (Split-ArgLine $spec.Args)
    $logPath = Join-Path $out ("{0}.log" -f $spec.Tag)
    Write-Host ("[{0}] running ..." -f $name) -ForegroundColor Cyan
    $text = Invoke-Engine $exe $argv $spec.Env $logPath $TimeoutSec
    $ids = Get-Ids $text
    $speed = Get-Speed $text

    if ($ids -eq '') {
        Write-Host ("FAIL {0}: no 'generated ids' line (crash? see {1})" -f $name, $logPath) -ForegroundColor Red
        $fail++; $rows += [pscustomobject]@{ Model = $name; Ids = 'MISSING'; Decode = $speed; Verdict = 'FAIL' }
        continue
    }

    if ($Record -or $spec.Expect -eq '') {
        if (-not $Record) {
            Write-Host ("FAIL {0}: no frozen expectation; record it with -Record" -f $name) -ForegroundColor Red
            $fail++
        }
        Write-Host ("RECORD {0}: {1}" -f $name, $ids) -ForegroundColor Yellow
        $rows += [pscustomobject]@{ Model = $name; Ids = $ids; Decode = $speed; Verdict = 'RECORD' }
        continue
    }

    if ($ids -eq $spec.Expect) {
        Write-Host ("PASS {0}: ids exact, decode {1} tok/s" -f $name, $speed) -ForegroundColor Green
        $rows += [pscustomobject]@{ Model = $name; Ids = 'exact'; Decode = $speed; Verdict = 'PASS' }
    } else {
        Write-Host ("FAIL {0}: ids moved, decode {1} tok/s" -f $name, $speed) -ForegroundColor Red
        Write-Host ("  want {0}" -f $spec.Expect)
        Write-Host ("  got  {0}" -f $ids)
        $fail++
        $rows += [pscustomobject]@{ Model = $name; Ids = 'moved'; Decode = $speed; Verdict = 'FAIL' }
    }
}

if ($Ppl) {
    if (-not (Test-Path -LiteralPath $pplExe)) { throw "no perplexity binary: $pplExe (build target ninfer-perplexity)" }
    if (-not (Test-Path -LiteralPath $PplGate.Text)) { throw "no corpus: $($PplGate.Text)" }
    Assert-Idle
    $reportDir = Join-Path $out 'ppl'
    if (Test-Path -LiteralPath $reportDir) { Remove-Item -LiteralPath $reportDir -Recurse -Force }
    $tsv = Join-Path $out 'ppl.tsv'
    if (Test-Path -LiteralPath $tsv) { Remove-Item -LiteralPath $tsv -Force }
    $argv = @(
        $PplGate.Artifact, '--text', $PplGate.Text, '--context', '4096', '--stride', '2048',
        '--kv-dtype', 'fp8', '--output', $reportDir, '--token-logprobs', $tsv, '--token-topk', '8'
    )
    Write-Host '[ppl] running ...' -ForegroundColor Cyan
    $text = Invoke-Engine $pplExe $argv $PplGate.Env (Join-Path $out 'ppl.log') $TimeoutSec
    $value = [double](Get-Content -Raw (Join-Path $reportDir 'report.json') | ConvertFrom-Json).overall.perplexity
    $hash = (Get-FileHash -LiteralPath $tsv -Algorithm SHA256).Hash.ToLowerInvariant()
    $delta = [math]::Abs($value - $PplGate.Expect) / $PplGate.Expect
    $okPpl = $delta -le 0.0005
    $okHash = $hash.StartsWith($PplGate.Sha256)
    if ($okPpl -and $okHash) {
        Write-Host ("PASS ppl: {0:F4} (gate {1:F4}) dump {2}" -f $value, $PplGate.Expect, $hash.Substring(0, 16)) -ForegroundColor Green
        $rows += [pscustomobject]@{ Model = 'qwen4exp-ppl'; Ids = $hash.Substring(0, 16); Decode = ('{0:F4}' -f $value); Verdict = 'PASS' }
    } else {
        Write-Host ("FAIL ppl: {0:F4} (gate {1:F4}, delta {2:P3}) dump {3}" -f $value, $PplGate.Expect, $delta, $hash) -ForegroundColor Red
        $fail++
        $rows += [pscustomobject]@{ Model = 'qwen4exp-ppl'; Ids = $hash.Substring(0, 16); Decode = ('{0:F4}' -f $value); Verdict = 'FAIL' }
    }
}

Write-Host ''
$rows | Format-Table -AutoSize | Out-String | Write-Host
if ($fail -gt 0) {
    Write-Host ("GATE FAIL ({0} check(s))" -f $fail) -ForegroundColor Red
    exit 1
}
Write-Host 'GATE OK' -ForegroundColor Green
exit 0
