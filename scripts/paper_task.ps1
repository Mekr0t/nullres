<#
Registers (or with -Remove removes) a Windows scheduled task for the current
user that runs `python -m nullres paper run` at 00:03, 04:03, 08:03, 12:03,
16:03 and 20:03 UTC. No administrator rights. It runs while the user is logged
on; a start missed while the PC was off is made up as soon as it can be, and
one run journals every bar that was missed.

The trigger times carry a "Z", so Windows keeps them in UTC across daylight
saving changes. Output goes to data\paper\task.log, which git ignores.

    powershell -ExecutionPolicy Bypass -File scripts\paper_task.ps1
    powershell -ExecutionPolicy Bypass -File scripts\paper_task.ps1 -Remove
#>
param(
    [switch]$Remove,
    [switch]$Run,          # used by the task itself
    [string]$Python = "",
    [string]$TaskName = "nullres-paper"
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot

if ($Remove) {
    if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Output "removed task $TaskName"
    } else {
        Write-Output "no task $TaskName"
    }
    return
}

if (-not $Python) {
    foreach ($venv in ".venv313", ".venv") {
        $candidate = Join-Path $repo "$venv\Scripts\python.exe"
        if (Test-Path $candidate) { $Python = $candidate; break }
    }
}
if (-not $Python) { $Python = (Get-Command python).Source }

if ($Run) {
    Set-Location $repo
    $logDir = Join-Path $repo "data\paper"
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $log = Join-Path $logDir "task.log"
    # Native stderr must not stop the script.
    $ErrorActionPreference = "Continue"
    $env:PYTHONIOENCODING = "utf-8"
    $stamp = (Get-Date).ToUniversalTime().ToString("yyyy-MM-dd HH:mm:ss")
    Add-Content -Path $log -Value "--- $stamp UTC" -Encoding utf8
    & $Python -m nullres paper run 2>&1 |
        ForEach-Object { "$_" } |
        Add-Content -Path $log -Encoding utf8
    # Empty when Python could not be started at all, which is not a success.
    if ($null -eq $LASTEXITCODE) { exit 1 }
    exit $LASTEXITCODE
}

$script = $PSCommandPath
$arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden " +
    "-File `"$script`" -Run -Python `"$Python`""
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $arguments `
    -WorkingDirectory $repo

$triggers = foreach ($hour in 0, 4, 8, 12, 16, 20) {
    $trigger = New-ScheduledTaskTrigger -Daily -At "00:03"
    $trigger.StartBoundary = "2026-01-01T{0:d2}:03:00Z" -f $hour
    $trigger
}

$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 1)
$principal = New-ScheduledTaskPrincipal `
    -UserId "$env:USERDOMAIN\$env:USERNAME" `
    -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $triggers `
    -Settings $settings -Principal $principal -Force `
    -Description "nullres paper trading: journal targets, no orders" | Out-Null
Write-Output "registered task $TaskName using $Python"
