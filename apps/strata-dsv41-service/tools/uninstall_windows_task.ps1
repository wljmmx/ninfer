param(
    [string]$TaskName = "StrataDsv41Service"
)

$ErrorActionPreference = "Stop"
$existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($null -eq $existing) {
    Write-Host "Task Scheduler task '$TaskName' is not registered"
    return
}
Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
Write-Host "Unregistered Task Scheduler task '$TaskName' (the service process, if running, must be stopped separately)"
