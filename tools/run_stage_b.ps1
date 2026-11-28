# Stage B pipeline: extra potrace traces, re-tokenize, train. Each step logs to runs\stage_b_icons\
# and the pipeline stops at the first data step that fails (see pipeline.log).
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_stage_b.ps1             # everything
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_stage_b.ps1 -TrainOnly  # (re)start training
#   ... -TrainOnly -Config configs\stage_b_icons_aug.toml -Name stage_b_icons_aug       # another stage B config
# Training runs with --resume auto, so after a crash it continues from runs\stage_b_icons\last.pt,
# up to -Retries times, waiting a minute between tries.
param([switch]$TrainOnly, [int]$Retries = 5, [string]$Config = 'configs\stage_b_icons.toml',
      [string]$Name = 'stage_b_icons')
$root = Split-Path -Parent $PSScriptRoot
$py = 'F:\Anaconda\envs\svgclean\python.exe'
$logs = Join-Path $root "runs\$Name"
New-Item -ItemType Directory -Force $logs | Out-Null
Set-Location $root

function Log($msg) { "$(Get-Date -Format s) $msg" | Add-Content "$logs\pipeline.log" }

function Run($name, [string[]]$argv) {
    Log "start $name"
    $p = Start-Process -FilePath $py -ArgumentList $argv -WorkingDirectory $root -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput "$logs\$name.log" -RedirectStandardError "$logs\$name.err"
    Log "end   $name, exit code $($p.ExitCode)"
    return $p.ExitCode
}

if (-not $TrainOnly) {
    $steps = @(
        @('traces_material', @('-u', 'scripts\add_traces.py', '--processed', 'data\processed', '--sets', 'material-symbols', '--extra', '3')),
        @('traces_icons_new', @('-u', 'scripts\add_traces.py', '--processed', 'data\processed_icons_new', '--extra', '3')),
        @('tokenize_material', @('-u', 'scripts\tokenize_dataset.py', '--processed', 'data\processed', '--out', 'data\tokens\material', '--sets', 'material-symbols')),
        @('tokenize_icons_new', @('-u', 'scripts\tokenize_dataset.py', '--processed', 'data\processed_icons_new', '--out', 'data\tokens\icons_new'))
    )
    foreach ($s in $steps) {
        if ((Run $s[0] $s[1]) -ne 0) { Log "stopped: $($s[0]) failed"; exit 1 }
    }
}

$stamp = Get-Date -Format 'MMdd_HHmm'
for ($i = 1; $i -le $Retries; $i++) {
    $code = Run "train_${stamp}_try$i" @('-u', 'scripts\train.py', '--config', $Config, '--resume', 'auto')
    if ($code -eq 0) { Log 'pipeline done'; exit 0 }
    Log "training stopped with exit code $code; resuming from last.pt in 60 s"
    Start-Sleep -Seconds 60
}
Log "stopped: training failed $Retries times"
exit 1
