# More emoji designs (Nov 20): Noto v1, EmojiOne v1 and OpenMoji (strokes turned into fills by picosvg).
# Built into their own folders so the existing emoji data, and the test pairs every earlier
# model was scored on, stay exactly as they are. Splits are hashed by emoji family, so a
# family keeps the same split in both folders.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\build_emoji_more.ps1
# Logs: data\build_emoji_more.log and data\build_emoji_more_<step>.log/.err
$root = Split-Path -Parent $PSScriptRoot
$py = 'F:\Anaconda\envs\svgclean\python.exe'
Set-Location $root
$sets = @('noto-v1', 'emojione-v1', 'openmoji')
function Log($msg) { "$(Get-Date -Format s) $msg" | Add-Content 'data\build_emoji_more.log' }
function Run($name, [string[]]$argv) {
    Log "start $name"
    $p = Start-Process -FilePath $py -ArgumentList $argv -WorkingDirectory $root -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput "data\build_emoji_more_$name.log" -RedirectStandardError "data\build_emoji_more_$name.err"
    Log "end   $name, exit code $($p.ExitCode)"
    if ($p.ExitCode -ne 0) { Log "stopped"; exit 1 }
}
Run 'fetch' (@('-u', 'scripts\fetch_icons.py', '--sets') + $sets)
Run 'build' (@('-u', 'scripts\build_dataset.py', '--out', 'data\processed_emoji_more', '--workers', '18', '--sets') + $sets)
Run 'traces' @('-u', 'scripts\add_traces.py', '--processed', 'data\processed_emoji_more', '--tracer', 'vtracer', '--extra', '3')
Run 'tokenize' @('-u', 'scripts\tokenize_dataset.py', '--processed', 'data\processed_emoji_more',
                 '--out', 'data\tokens_inline\emoji_more', '--inline-color')
Log "done"
