# Two quick diagnostics on the inline Stage C model (no training):
#   1. teacher-forced accuracy by input length, VTracer vs synthetic, train and val
#      (length, capacity, or something about VTracer input?)
#   2. the "right colours, colour IoU < 0.95" outputs split by shape IoU
#      (are colours still put on the wrong shapes, or is the geometry off?)
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\checks_nov19.ps1
$root = Split-Path -Parent $PSScriptRoot
$py = 'F:\Anaconda\envs\svgclean\python.exe'
$out = Join-Path $root 'results\eval_logs\checks_nov19.log'
$ck = 'runs/stage_c_emoji_flat_inline/last.pt'
"# $(Get-Date -Format s)" | Set-Content $out
$jobs = @(
    @('length', @('-u', 'scripts\loss_by_source.py', '--ckpt', $ck, '--dirs', 'data/tokens_inline/emoji',
                  '--sources', 'synthetic', 'vtracer', '--length-bins', '512', '1024', '1536', '--n', '400', '--batch', '16')),
    @('colour_emoji', @('-u', 'scripts\colour_check.py', '--ckpt', $ck, '--dirs', 'data/tokens_inline/emoji', '--n', '300')),
    @('colour_designer', @('-u', 'scripts\colour_check.py', '--ckpt', $ck, '--dirs', 'data/tokens_inline/emoji',
                           '--split', 'test_designer', '--n', '300'))
)
foreach ($j in $jobs) {
    $t0 = Get-Date
    $o = & $py @($j[1]) 2>&1 | Where-Object { $_ -notmatch 'Warning|warn' }
    $s = [int]((Get-Date) - $t0).TotalSeconds
    "== $($j[0]) ($s s)" | Add-Content $out
    $o | Add-Content $out
}
"# done $(Get-Date -Format s)" | Add-Content $out
