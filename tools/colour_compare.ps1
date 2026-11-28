# Colour breakdown of the palette and inline Stage C models on the same emoji test drawings,
# timed so the two decode speeds can be compared in the same GPU state, plus loss by source.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\colour_compare.ps1
$root = Split-Path -Parent $PSScriptRoot
$py = 'F:\Anaconda\envs\svgclean\python.exe'
$out = Join-Path $root 'results\eval_logs\colour_compare.log'
"# $(Get-Date -Format s)" | Set-Content $out
$jobs = @(
    @('palette', @('-u', 'scripts\colour_check.py', '--ckpt', 'runs/stage_c_emoji_flat_warm/last.pt', '--dirs', 'data/tokens/emoji')),
    @('inline', @('-u', 'scripts\colour_check.py', '--ckpt', 'runs/stage_c_emoji_flat_inline/last.pt', '--dirs', 'data/tokens_inline/emoji')),
    @('palette_designer', @('-u', 'scripts\colour_check.py', '--ckpt', 'runs/stage_c_emoji_flat_warm/last.pt', '--dirs', 'data/tokens/emoji', '--split', 'test_designer')),
    @('inline_designer', @('-u', 'scripts\colour_check.py', '--ckpt', 'runs/stage_c_emoji_flat_inline/last.pt', '--dirs', 'data/tokens_inline/emoji', '--split', 'test_designer')),
    @('loss_inline', @('-u', 'scripts\loss_by_source.py', '--ckpt', 'runs/stage_c_emoji_flat_inline/last.pt', '--dirs', 'data/tokens_inline/emoji', '--n', '1000'))
)
foreach ($j in $jobs) {
    $t0 = Get-Date
    $o = & $py @($j[1]) 2>&1 | Where-Object { $_ -notmatch 'Warning|warn' }
    $s = [int]((Get-Date) - $t0).TotalSeconds
    "== $($j[0]) ($s s)" | Add-Content $out
    $o | Add-Content $out
}
"# done $(Get-Date -Format s)" | Add-Content $out
