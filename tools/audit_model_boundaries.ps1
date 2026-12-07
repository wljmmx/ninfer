# Audits the model boundary the campaign plan fixes:
#  - a family directory never includes another family directory (only common/ and ops/core);
#  - the shared text engine (src/models/common/text_arch/) never includes a family directory;
#  - the shared program/planner never branches on the model family (Architecture:: inside program/).
#
# Exit code 0 = the boundary holds, 1 = a violation (printed with file:line).
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$violations = New-Object System.Collections.Generic.List[string]

$families = @('qwen3_8_flash', 'qwen4_35b')
$shared = Join-Path $repo 'src\models\common\text_arch'

function Get-Sources($root) {
    Get-ChildItem $root -Recurse -Include '*.h', '*.hpp', '*.cpp', '*.cu', '*.cuh' -File |
        Where-Object { $_.FullName -notmatch '\\build' }
}

# 1. family -> other family includes
foreach ($f in $families) {
    $dir = Join-Path $repo "src\models\$f"
    if (-not (Test-Path $dir)) { continue }
    foreach ($other in $families) {
        if ($other -eq $f) { continue }
        Get-Sources $dir | Select-String -SimpleMatch "#include `"models/$other/" | ForEach-Object {
            $violations.Add(("family include: {0}:{1} includes models/{2}/" -f $_.Path.Replace("$repo\", ''), $_.LineNumber, $other))
        }
    }
}

# 2. shared engine -> family include
if (Test-Path $shared) {
    foreach ($f in $families) {
        Get-Sources $shared | Select-String -SimpleMatch "#include `"models/$f/" | ForEach-Object {
            $violations.Add(("shared->family: {0}:{1} includes models/{2}/" -f $_.Path.Replace("$repo\", ''), $_.LineNumber, $f))
        }
    }
}

# 3. the shared program/planner must stay family-free: no Architecture:: branch outside the registry seams
$program = Join-Path $shared 'program'
if (Test-Path $program) {
    Get-Sources $program | Select-String -Pattern 'Architecture::' | ForEach-Object {
        $violations.Add(("program branches on family: {0}:{1} {2}" -f $_.Path.Replace("$repo\", ''), $_.LineNumber, $_.Line.Trim()))
    }
}

Write-Host "model boundary audit: $($violations.Count) violation(s)"
foreach ($v in $violations) { Write-Host "  $v" }
if ($violations.Count -gt 0) { exit 1 }
exit 0
