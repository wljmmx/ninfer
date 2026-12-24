param(
    [Parameter(Mandatory = $true)][string]$Python,
    [Parameter(Mandatory = $true)][string]$Model,
    [string]$Engram = "",
    [string]$Exe = "",
    [string]$HostAddress = "127.0.0.1",
    [int]$Port = 8080,
    [int]$MaxContext = 32768,
    [int]$Parallel = 1,
    [string]$ApiKey = "",
    [string]$CudaBin = "",
    [string]$TaskName = "StrataDsv41Service",
    [string]$LogDir = "",
    [switch]$DryRun,
    [switch]$Force
)

# Registers a Task Scheduler launcher for the standalone DSV41 service.
# This is NOT a Windows SCM service; it uses the current-user logon trigger.
# The service runs under tools\memory_guard.py with timeout disabled and the
# safe 32K / parallel 1 defaults unless explicitly overridden.
$ErrorActionPreference = "Stop"
$AppDir = Split-Path -Parent $PSScriptRoot
$RepoRoot = Split-Path -Parent (Split-Path -Parent $AppDir)

if (-not (Test-Path $Python)) {
    $cmd = Get-Command $Python -ErrorAction SilentlyContinue
    if ($null -eq $cmd) { throw "Python executable not found: $Python" }
    $Python = $cmd.Source
}
$Python = (Resolve-Path $Python).Path
if (-not (Test-Path $Model)) { throw "Model shard not found: $Model" }
if ($Engram -and -not (Test-Path $Engram)) { throw "Engram not found: $Engram" }
if (-not $Exe) {
    $candidates = @(
        (Join-Path $RepoRoot "build-strata-dsv41\strata-dsv41.exe"),
        (Join-Path $AppDir "strata-dsv41.exe")
    )
    $Exe = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $Exe -or -not (Test-Path $Exe)) { throw "Engine executable not found (pass -Exe): $Exe" }
if (-not $LogDir) { $LogDir = Join-Path $env:LOCALAPPDATA "StrataDsv41Service" }
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
if (-not (Test-Path $LogDir)) { throw "Could not create LogDir: $LogDir" }

$guard = Join-Path $PSScriptRoot "memory_guard.py"
if (-not (Test-Path $guard)) { throw "memory_guard.py not found: $guard" }
$guardLog = Join-Path $LogDir "guard.json"
$serviceLog = Join-Path $LogDir "service.log"

function Quote-Arg([string]$value) { return '"' + $value.Replace('"', '\"') + '"' }

$service = @(
    "`"$Python`"", "-m", "strata_dsv41_service",
    "--model", (Quote-Arg $Model),
    "--exe", (Quote-Arg $Exe),
    "--host", $HostAddress,
    "--port", "$Port",
    "--max-context", "$MaxContext",
    "--parallel", "$Parallel",
    "--log-level", "INFO",
    "--log-file", (Quote-Arg $serviceLog)
)
if ($Engram) { $service += @("--engram", (Quote-Arg $Engram)) }
if ($ApiKey) { $service += @("--api-key", (Quote-Arg $ApiKey)) }
if ($CudaBin) { $service += @("--cuda-bin", (Quote-Arg $CudaBin)) }

$guardArgs = @(
    "`"$guard`"",
    "--min-avail-mb", "6000",
    "--min-commit-mb", "8000",
    "--min-vram-mb", "128",
    "--max-tree-rss-mb", "40000",
    "--max-tree-commit-mb", "65000",
    "--start-min-avail-mb", "16000",
    "--timeout-sec", "0",
    "--log", (Quote-Arg $guardLog),
    "--"
)
$arguments = ($guardArgs + $service) -join " "

$action = New-ScheduledTaskAction -Execute $Python -Argument $arguments -WorkingDirectory $AppDir
$user = "$env:USERDOMAIN\$env:USERNAME"
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew

$plan = [ordered]@{
    task = $TaskName
    kind = "Task Scheduler launcher (current-user logon), NOT a Windows SCM service"
    working_directory = $AppDir
    executable = $Python
    arguments = $arguments
    guard_log = $guardLog
    service_log = $serviceLog
    task_action = $action
    trigger = $trigger
    principal = $principal
    settings = $settings
}
if ($DryRun) {
    $plan | ConvertTo-Json -Depth 5
    return
}
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger `
    -Principal $principal -Settings $settings -Force:$Force | Out-Null
Write-Host "Registered Task Scheduler launcher '$TaskName' for $user"
Write-Host "Guard log: $guardLog; service log: $serviceLog"
