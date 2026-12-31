#requires -Version 7.0
<#
Tree-16 default-ON GPU comparison harness (task-63).

Runs the same DFlash2 artifact + flags twice per prompt: chain (NINFER_DF2_TREE16_CAL=0) and
tree (NINFER_DF2_TREE16_CAL=1), both with BF16 non-streamed QSA (NINFER_QSA_STREAMED=0), greedy,
no CUDA graph (tree is eager-only). It saves stdout/stderr per prompt and mode, then reports:
  * completion (exit code, timeout, wall time)
  * generated token ids (when the CLI prints them in a regex-matchable form, -IdsPattern; or an
    explicit ids file -IdsFileArgument pattern) and the first differing token index
  * PPL / acceptance numbers when the output carries them (-PplPattern / -AcceptPattern)
  * tree path log markers from stderr ([tree16], scratch/tier grant, qsa errors, logic_error)
The default patterns are best-effort hooks; pass your CLI's real format via the parameters. The
script does NOT decide pass/fail: the lead reviews summary.csv against the acceptance criteria in
docs/maintainer/dflash2-tree16-default-on-t63.md.

PromptsFile: one prompt per line as "name|text" (blank lines and lines starting with # ignored).
Example:
  pwsh tests/ops/dflash2/tree16_gpu_compare.ps1 -Exe .\build-win\apps\ninfer.exe `
    -Artifact R:\path\to\q4lite.gguf -PromptsFile prompts.txt -OutDir .\tree16-gate
#>
param(
    [Parameter(Mandatory = $true)][string]$Exe,
    [Parameter(Mandatory = $true)][string]$Artifact,
    [Parameter(Mandatory = $true)][string]$PromptsFile,
    [Parameter(Mandatory = $true)][string]$OutDir,
    [string]$BaseArgs = "--spec dflash2 --draft-tokens 7 --kv-dtype bf16 --greedy --no-cuda-graph --max-context 2048 --max-new 64",
    [int]$TimeoutSec = 900,
    [string]$IdsPattern = '^\s*tokens\s+generated ids\s+([0-9\s]+)\s*$',
    [string]$PplPattern = 'ppl\s*[=:]\s*([0-9.]+)',
    [string]$AcceptPattern = 'dflash2 acceptance rate\s+([0-9.]+)%'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (-not (Test-Path -LiteralPath $Exe)) { throw "Exe not found: $Exe" }
if (-not (Test-Path -LiteralPath $Artifact)) { throw "Artifact not found: $Artifact" }
if (-not (Test-Path -LiteralPath $PromptsFile)) { throw "PromptsFile not found: $PromptsFile" }
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null

function Quote-Arg([string]$a) {
    if ($a -match '[\s"]') { return '"' + ($a -replace '"', '\"') + '"' }
    return $a
}

function Get-LastNumber([string]$text, [string]$pattern) {
    if ([string]::IsNullOrEmpty($pattern)) { return $null }
    $m = [regex]::Matches($text, $pattern, [System.Text.RegularExpressions.RegexOptions]::Multiline)
    if ($m.Count -eq 0) { return $null }
    return [double]$m[$m.Count - 1].Groups[1].Value
}

function Get-TokenIds([string]$text, [string]$pattern) {
    if ([string]::IsNullOrEmpty($pattern)) { return @() }
    $m = [regex]::Matches($text, $pattern, [System.Text.RegularExpressions.RegexOptions]::Multiline)
    if ($m.Count -eq 0) { return @() }
    $raw = $m[$m.Count - 1].Groups[1].Value
    $ids = @()
    foreach ($piece in ($raw -split '[,;\s]+')) {
        if ($piece -match '^-?\d+$') { $ids += [int]$piece }
    }
    return $ids
}

$prompts = @()
foreach ($line in Get-Content -LiteralPath $PromptsFile) {
    $trim = $line.Trim()
    if ($trim -eq '' -or $trim.StartsWith('#')) { continue }
    $bar = $trim.IndexOf('|')
    if ($bar -lt 1) { throw "Prompt line needs 'name|text': $trim" }
    $prompts += [pscustomobject]@{
        name = $trim.Substring(0, $bar).Trim()
        text = $trim.Substring($bar + 1).Trim()
    }
}
if ($prompts.Count -eq 0) { throw 'PromptsFile has no prompts' }

$baseArgList = @($BaseArgs -split '\s+' | Where-Object { $_ -ne '' })
$summary = New-Object System.Collections.Generic.List[object]

foreach ($prompt in $prompts) {
    $promptFile = Join-Path $OutDir ($prompt.name + '.prompt.txt')
    Set-Content -LiteralPath $promptFile -Value $prompt.text -Encoding utf8
    $results = @{}
    foreach ($mode in @('chain', 'tree')) {
        $env:NINFER_DF2_TREE16_CAL = if ($mode -eq 'tree') { '1' } else { '0' }
        $env:NINFER_QSA_STREAMED = '0'
        $argList = @($Artifact) + $baseArgList + @('--prompt', $prompt.text)
        $argString = ($argList | ForEach-Object { Quote-Arg $_ }) -join ' '
        $outFile = Join-Path $OutDir ($prompt.name + '.' + $mode + '.out.txt')
        $errFile = Join-Path $OutDir ($prompt.name + '.' + $mode + '.err.txt')
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $proc = Start-Process -FilePath $Exe -ArgumentList $argString -NoNewWindow -PassThru `
            -RedirectStandardOutput $outFile -RedirectStandardError $errFile
        $timedOut = $false
        if (-not $proc.WaitForExit($TimeoutSec * 1000)) {
            $timedOut = $true
            try { $proc.Kill($true) } catch { try { $proc.Kill() } catch { } }
        }
        $sw.Stop()
        $stdout = if (Test-Path -LiteralPath $outFile) { Get-Content -LiteralPath $outFile -Raw } else { '' }
        $stderr = if (Test-Path -LiteralPath $errFile) { Get-Content -LiteralPath $errFile -Raw } else { '' }
        $results[$mode] = [pscustomobject]@{
            exit = if ($timedOut) { -999 } else { $proc.ExitCode }
            timedOut = $timedOut
            seconds = [math]::Round($sw.Elapsed.TotalSeconds, 3)
            ids = @(Get-TokenIds $stdout $IdsPattern)
            ppl = Get-LastNumber $stdout $PplPattern
            accept = Get-LastNumber $stderr $AcceptPattern
            treeLogs = ([regex]::Matches($stderr, '\[tree16\]')).Count
            blocked = ([regex]::Matches($stderr, 'tree16_scratch_blocked_chain')).Count
            errors = ([regex]::Matches($stderr, 'logic_error|CUDA error|worker failed|uncaught exception')).Count
        }
    }
    $c = $results['chain']; $t = $results['tree']
    $firstDiff = -1
    $idsLen = [math]::Min($c.ids.Count, $t.ids.Count)
    for ($i = 0; $i -lt $idsLen; $i++) {
        if ($c.ids[$i] -ne $t.ids[$i]) { $firstDiff = $i; break }
    }
    if ($firstDiff -eq -1 -and $c.ids.Count -ne $t.ids.Count) { $firstDiff = $idsLen }
    $row = [pscustomobject]@{
        prompt          = $prompt.name
        chain_exit      = $c.exit
        tree_exit       = $t.exit
        chain_timed_out = $c.timedOut
        tree_timed_out  = $t.timedOut
        chain_seconds   = $c.seconds
        tree_seconds    = $t.seconds
        chain_ids       = $c.ids.Count
        tree_ids        = $t.ids.Count
        first_diff      = $firstDiff
        chain_ppl       = $c.ppl
        tree_ppl        = $t.ppl
        chain_accept    = $c.accept
        tree_accept     = $t.accept
        tree_logs       = $t.treeLogs
        tree_blocked    = $t.blocked
        tree_errors     = $t.errors
        chain_errors    = $c.errors
    }
    $summary.Add($row)
}

$csv = Join-Path $OutDir 'summary.csv'
$summary | Export-Csv -LiteralPath $csv -NoTypeInformation -Encoding utf8
$summary | Format-Table -AutoSize | Out-String -Width 240 | Write-Host
Write-Host "summary: $csv"
Write-Host 'Acceptance criteria: docs/maintainer/dflash2-tree16-default-on-t63.md'
