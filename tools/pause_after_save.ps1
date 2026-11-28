# Stop a training run right after its next checkpoint, so no steps are lost.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\pause_after_save.ps1 -Run stage_c_mmsvg -Wrapper 33764
# -Wrapper is the PID of the run_stage_b.ps1 process (killing it with /T also stops train.py and
# keeps the wrapper from restarting it). Resume later with run_stage_b.ps1 -TrainOnly (--resume auto).
param([Parameter(Mandatory)][string]$Run, [Parameter(Mandatory)][int]$Wrapper)
$d = Join-Path (Split-Path -Parent $PSScriptRoot) "runs\$Run"
$t0 = (Get-Item "$d\last.pt").LastWriteTime
$log = "$d\pause_watch.log"
"$(Get-Date -Format s) waiting for a save newer than $t0" | Set-Content $log
while ($true) {
    Start-Sleep 5
    $t = (Get-Item "$d\last.pt").LastWriteTime
    if ($t -gt $t0 -and -not (Test-Path "$d\last.tmp")) { break }
}
Start-Sleep 3
"$(Get-Date -Format s) last.pt saved at $t; stopping wrapper $Wrapper" | Add-Content $log
taskkill /PID $Wrapper /T /F 2>&1 | Out-String | Add-Content $log
"$(Get-Date -Format s) stopped" | Add-Content $log
