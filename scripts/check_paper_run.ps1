# Pops up a message if a paper run failed or never happened.
# Written without Python on purpose, so a broken Python setup is still reported.
param([datetime]$Now = (Get-Date), [int]$WaitMinutes = 20, [switch]$NoPopup)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$logDir = Join-Path $root 'logs\paper_test'
New-Item -ItemType Directory -Force $logDir | Out-Null
$alerted = Join-Path $logDir 'alerted.txt'

function Send-Alert([string]$Text) {
    Add-Content (Join-Path $logDir 'alerts.log') "$(Get-Date -Format s) $Text" -Encoding UTF8
    Write-Output $Text
    if (-not $NoPopup) {
        [void](New-Object -ComObject WScript.Shell).Popup($Text, 0, 'Vegapunk paper test', 0x1030)
    }
}

try {
    $cfg = Get-Content (Join-Path $root 'config\paper_test.json') -Raw | ConvertFrom-Json
    $due = $Now.Date
    if ($Now.TimeOfDay -lt [timespan]$cfg.run_after) { $due = $due.AddDays(-1) }
    $sessions = @()
    for ($d = [datetime]$cfg.start; $d -le $due; $d = $d.AddDays(1)) {
        $day = $d.ToString('yyyy-MM-dd')
        if ($d.DayOfWeek -notin 'Saturday', 'Sunday' -and $day -notin $cfg.holidays) { $sessions += $day }
    }
    if (-not $sessions) { Write-Output 'Nothing due yet'; exit 0 }
    $latest = $sessions[-1]

    $deadline = (Get-Date).AddMinutes($WaitMinutes)
    while ($true) {
        $stateFile = Join-Path $root 'data\trades\portfolio_state.json'
        $done = @()
        if (Test-Path $stateFile) {
            $done = @((Get-Content $stateFile -Raw | ConvertFrom-Json).daily_log | ForEach-Object { $_.date })
        }
        $status = $null
        $statusFile = Join-Path $logDir 'status.json'
        if (Test-Path $statusFile) { $status = Get-Content $statusFile -Raw | ConvertFrom-Json }
        $current = $status -and $status.session -eq $latest
        $finished = $current -and $status.state -ne 'RUNNING'
        if (($latest -in $done -and -not ($current -and $status.state -eq 'RUNNING')) -or $finished) { break }
        if ((Get-Date) -ge $deadline) { break }
        Start-Sleep -Seconds 30
    }

    $seen = @()
    if (Test-Path $alerted) { $seen = @(Get-Content $alerted) }
    $lines = @()
    foreach ($day in $sessions) {
        if ($day -in $seen) { continue }
        $why = ''
        if ($status -and $status.session -eq $day) { $why = "$($status.state): $($status.message)" }
        if ($day -notin $done) {
            if (-not $why) { $why = 'the task never started (PC off or logged out?)' }
            $lines += "$day - NO PAPER RUN. $why"
        } elseif ($why -like 'WARNING*') {
            $lines += "$day - trades were recorded, but with a problem. $why"
        } else { continue }
        Add-Content $alerted $day
    }
    if ($lines) { Send-Alert (($lines -join "`n") + "`n`nLogs: $logDir") }
    elseif ($latest -in $done) { Write-Output "OK: $latest is recorded" }
    else { Write-Output "$latest is missing, already reported" }
} catch {
    Send-Alert "The paper-run check itself failed: $_"
    exit 1
}
