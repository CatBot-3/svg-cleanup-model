# Inline-colour Stage C: write the token files in the inline layout (data\tokens_inline\...), then train
# configs\stage_c_emoji_flat_inline.toml with automatic resume (tools\run_stage_b.ps1 -TrainOnly).
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_stage_c_inline.ps1
param([switch]$TrainOnly)
$root = Split-Path -Parent $PSScriptRoot
$py = 'F:\Anaconda\envs\svgclean\python.exe'
$logs = Join-Path $root 'runs\stage_c_emoji_flat_inline'
New-Item -ItemType Directory -Force $logs | Out-Null
Set-Location $root
function Log($msg) { "$(Get-Date -Format s) $msg" | Add-Content "$logs\pipeline.log" }
if (-not $TrainOnly) {
    $steps = @(
        @('tokenize_material', @('-u', 'scripts\tokenize_dataset.py', '--inline-color', '--processed', 'data\processed',
                                 '--out', 'data\tokens_inline\material', '--sets', 'material-symbols', '--workers', '12')),
        @('tokenize_icons_new', @('-u', 'scripts\tokenize_dataset.py', '--inline-color', '--processed', 'data\processed_icons_new',
                                  '--out', 'data\tokens_inline\icons_new', '--workers', '12')),
        @('tokenize_emoji', @('-u', 'scripts\tokenize_dataset.py', '--inline-color', '--processed', 'data\processed_emoji',
                              '--out', 'data\tokens_inline\emoji', '--workers', '12'))
    )
    foreach ($s in $steps) {
        Log "start $($s[0])"
        $p = Start-Process -FilePath $py -ArgumentList $s[1] -WorkingDirectory $root -NoNewWindow -Wait -PassThru `
            -RedirectStandardOutput "$logs\$($s[0]).log" -RedirectStandardError "$logs\$($s[0]).err"
        Log "end   $($s[0]), exit code $($p.ExitCode)"
        if ($p.ExitCode -ne 0) { Log "stopped: $($s[0]) failed"; exit 1 }
    }
}
& (Join-Path $PSScriptRoot 'run_stage_b.ps1') -TrainOnly -Config 'configs\stage_c_emoji_flat_inline.toml' -Name 'stage_c_emoji_flat_inline'
