# Score a Stage C checkpoint behind the render check:
#   emoji:    300 emoji test pairs (synthetic and VTracer mess) within the run's length caps
#   designer: 300 pairs of the held-out emoji designer set (fxemoji), never seen in training
#   material: the 300 Material Symbols pairs every earlier run was scored on, to catch forgetting
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\eval_stage_c.ps1 -Run stage_c_emoji_flat_warm
# With -SamePairs the three sets are exactly the pairs the first Stage C run was scored on (by pair id),
# read from -Tokens (e.g. data/tokens_inline for a model on the inline-colour layout):
#   ... -Run stage_c_emoji_flat_inline -Tokens data/tokens_inline -SamePairs
param([string]$Run = 'stage_c_emoji_flat_warm', [string]$Ckpt = 'last', [int]$Workers = 9,
      [string]$Tokens = 'data/tokens', [switch]$SamePairs)
$root = Split-Path -Parent $PSScriptRoot
$py = 'F:\Anaconda\envs\svgclean\python.exe'
$logs = Join-Path $root 'results\eval_logs'
New-Item -ItemType Directory -Force $logs | Out-Null
$common = @('-u', 'scripts\eval_model.py', '--ckpt', "runs\$Run\$Ckpt.pt", '--n', '300', '--samples', '8',
            '--workers', "$Workers", '--baselines', 'identity', 'oracle', 'inkscape:0.002', 'rdp_schneider:1.0', 'vtracer:3')
if ($SamePairs) {
    $runs = @(
        @("${Ckpt}_emoji", @('--dirs', "$Tokens/emoji", '--tag', "${Ckpt}_emoji",
                             '--pairs-from', 'results/eval/stage_c_emoji_flat_warm_test_last_emoji/rows.csv')),
        @("${Ckpt}_designer", @('--dirs', "$Tokens/emoji", '--split', 'test_designer', '--tag', "${Ckpt}_designer",
                                '--pairs-from', 'results/eval/stage_c_emoji_flat_warm_test_designer_last_designer/rows.csv')),
        @("${Ckpt}_material", @('--dirs', "$Tokens/material", '--tag', "${Ckpt}_material",
                                '--pairs-from', 'results/eval/stage_b_icons_aug_test_last_material/rows.csv'))
    )
} else {
    $runs = @(
        @("${Ckpt}_emoji", @('--dirs', "$Tokens/emoji", '--tag', "${Ckpt}_emoji")),
        @("${Ckpt}_designer", @('--dirs', "$Tokens/emoji", '--split', 'test_designer', '--tag', "${Ckpt}_designer")),
        @("${Ckpt}_material", @('--dirs', 'data/tokens/icons', '--sets', 'material-symbols', '--max-elements', '1',
                                '--max-src-len', '768', '--max-tgt-len', '512', '--tag', "${Ckpt}_material"))
    )
}
foreach ($r in $runs) {
    $p = Start-Process -FilePath $py -ArgumentList ($common + $r[1]) -WorkingDirectory $root -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput "$logs\${Run}_$($r[0]).log" -RedirectStandardError "$logs\${Run}_$($r[0]).err"
    "$(Get-Date -Format s) $Run $($r[0]) exit $($p.ExitCode)" | Add-Content "$logs\stage_c_eval.log"
}
