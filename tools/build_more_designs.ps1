# More distinct designs (Nov 27): six more MMSVG-Illustration shards (3 to 8, as set "mmsvg2", no drawing
# repeated from "mmsvg") and seven colour icon / emoji sets from Iconify (see fetch_icons.py). Built into
# their own folders, so every earlier data folder and test set stays as it is.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\build_more_designs.ps1
# Logs: data\build_more.log and data\build_more_<step>.log/.err
param([int]$Limit = 40000)
$root = Split-Path -Parent $PSScriptRoot
$py = 'F:\Anaconda\envs\svgclean\python.exe'
Set-Location $root
$ProgressPreference = 'SilentlyContinue'
$icons = @('streamline-emojis', 'streamline-color', 'streamline-flex-color', 'streamline-plump-color',
           'streamline-ultimate-color', 'marketeq', 'flat-color-icons')
function Log($msg) { "$(Get-Date -Format s) $msg" | Add-Content 'data\build_more.log' }
function Run($name, [string[]]$argv) {
    Log "start $name"
    $p = Start-Process -FilePath $py -ArgumentList $argv -WorkingDirectory $root -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput "data\build_more_$name.log" -RedirectStandardError "data\build_more_$name.err"
    Log "end   $name, exit code $($p.ExitCode)"
    if ($p.ExitCode -ne 0) { Log "stopped"; exit 1 }
}
New-Item -ItemType Directory -Force 'data\raw_mmsvg2' | Out-Null
foreach ($k in 3..8) {
    $f = "train-{0:D5}-of-00026.parquet" -f $k
    if (-not (Test-Path "data\raw_mmsvg2\$f")) {
        Log "download $f"
        Invoke-WebRequest -Uri "https://huggingface.co/datasets/OmniSVG/MMSVG-Illustration/resolve/main/data/$f" `
            -OutFile "data\raw_mmsvg2\$f.part" -UseBasicParsing
        Move-Item "data\raw_mmsvg2\$f.part" "data\raw_mmsvg2\$f"
    }
}
Log "downloads done"
Run 'fetch_icons' (@('-u', 'scripts\fetch_icons.py', '--sets') + $icons)
Run 'fetch_mmsvg' @('-u', 'scripts\fetch_mmsvg.py', '--parquet', 'data/raw_mmsvg2/*.parquet', '--limit', "$Limit",
                    '--workers', '16', '--set-name', 'mmsvg2', '--exclude-set', 'mmsvg')
Run 'build' (@('-u', 'scripts\build_dataset.py', '--out', 'data\processed_more', '--workers', '18', '--sets') + $icons + @('mmsvg2'))
Run 'traces' @('-u', 'scripts\add_traces.py', '--processed', 'data\processed_more', '--tracer', 'vtracer', '--extra', '3')
Run 'tokenize' @('-u', 'scripts\tokenize_dataset.py', '--processed', 'data\processed_more',
                 '--out', 'data\tokens_inline\more', '--inline-color')
Log "done"
