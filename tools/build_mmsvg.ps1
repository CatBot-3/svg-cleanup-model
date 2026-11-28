# Flat illustrations from MMSVG-Illustration (research/demo use; CC BY-NC-SA 4.0), built like the emoji:
# filter (scripts/fetch_mmsvg.py), pairs with synthetic mess and VTracer traces, extra traces, tokens.
# Needs the parquet shards in data\raw_mmsvg (see fetch_mmsvg.py). Own folders, so nothing earlier changes.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\build_mmsvg.ps1
# Logs: data\build_mmsvg.log and data\build_mmsvg_<step>.log/.err
param([int]$Limit = 20000)
$root = Split-Path -Parent $PSScriptRoot
$py = 'F:\Anaconda\envs\svgclean\python.exe'
Set-Location $root
function Log($msg) { "$(Get-Date -Format s) $msg" | Add-Content 'data\build_mmsvg.log' }
function Run($name, [string[]]$argv) {
    Log "start $name"
    $p = Start-Process -FilePath $py -ArgumentList $argv -WorkingDirectory $root -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput "data\build_mmsvg_$name.log" -RedirectStandardError "data\build_mmsvg_$name.err"
    Log "end   $name, exit code $($p.ExitCode)"
    if ($p.ExitCode -ne 0) { Log "stopped"; exit 1 }
}
Run 'fetch' @('-u', 'scripts\fetch_mmsvg.py', '--parquet', 'data/raw_mmsvg/*.parquet', '--limit', "$Limit", '--workers', '16')
Run 'build' @('-u', 'scripts\build_dataset.py', '--out', 'data\processed_mmsvg', '--workers', '18', '--sets', 'mmsvg')
Run 'traces' @('-u', 'scripts\add_traces.py', '--processed', 'data\processed_mmsvg', '--tracer', 'vtracer', '--extra', '3')
Run 'tokenize' @('-u', 'scripts\tokenize_dataset.py', '--processed', 'data\processed_mmsvg',
                 '--out', 'data\tokens_inline\mmsvg', '--inline-color')
Log "done"
