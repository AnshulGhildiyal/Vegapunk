# Registers the two paper-test tasks for the current user. Remove them with -Remove.
param([switch]$Remove)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$names = 'Vegapunk Paper Run', 'Vegapunk Paper Check'
if ($Remove) { $names | ForEach-Object { Unregister-ScheduledTask -TaskName $_ -Confirm:$false }; return }

$cfg = Get-Content (Join-Path $root 'config\paper_test.json') -Raw | ConvertFrom-Json
$weekdays = 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'
$user = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 5)

$run = New-ScheduledTaskAction -Execute (Join-Path $root '.venv\Scripts\pythonw.exe') `
    -Argument '-X utf8 scripts\scheduled_run.py' -WorkingDirectory $root
$check = New-ScheduledTaskAction -Execute 'powershell.exe' -WorkingDirectory $root `
    -Argument '-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File scripts\check_paper_run.ps1'

Register-ScheduledTask -TaskName $names[0] -Action $run -Principal $user -Settings $settings -Force `
    -Trigger (New-ScheduledTaskTrigger -Weekly -DaysOfWeek $weekdays -At $cfg.run_after) `
    -Description 'Vegapunk paper trading only: one simulated run after market close.' | Out-Null
Register-ScheduledTask -TaskName $names[1] -Action $check -Principal $user -Settings $settings -Force `
    -Trigger (New-ScheduledTaskTrigger -Weekly -DaysOfWeek $weekdays -At '19:00') `
    -Description 'Warns if the Vegapunk paper run failed or did not happen.' | Out-Null
Get-ScheduledTask -TaskName 'Vegapunk Paper*' | Get-ScheduledTaskInfo | Select-Object TaskName, NextRunTime
