# Score one Stage B checkpoint behind the render check, on two pair sets:
#   material: the 300 single-path Material Symbols test pairs every earlier run was scored on
#   full:     300 test pairs of Stage B's own scope (all icon sets, multi-element, primitives, long paths)
#   carbon:   300 Carbon test pairs (mostly multi-element, the icons with circles and rects)
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\eval_stage_b.ps1 -Ckpt last -Workers 9
#   ... -Run stage_b_icons_aug                         # another stage B run
param([string]$Ckpt = 'last', [int]$Workers = 9, [string]$Run = 'stage_b_icons')
$root = Split-Path -Parent $PSScriptRoot
$py = 'F:\Anaconda\envs\svgclean\python.exe'
$logs = Join-Path $root 'results\eval_logs'
New-Item -ItemType Directory -Force $logs | Out-Null
$common = @('-u', 'scripts\eval_model.py', '--ckpt', "runs\$Run\$Ckpt.pt", '--n', '300', '--samples', '8',
            '--workers', "$Workers")
$runs = @(
    @("${Ckpt}_material", @('--dirs', 'data/tokens/icons', '--sets', 'material-symbols', '--max-elements', '1',
                            '--max-src-len', '768', '--max-tgt-len', '512', '--tag', "${Ckpt}_material")),
    @("${Ckpt}_full", @('--tag', "${Ckpt}_full")),
    @("${Ckpt}_carbon", @('--sets', 'carbon', '--tag', "${Ckpt}_carbon"))
)
foreach ($r in $runs) {
    $p = Start-Process -FilePath $py -ArgumentList ($common + $r[1]) -WorkingDirectory $root -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput "$logs\${Run}_$($r[0]).log" -RedirectStandardError "$logs\${Run}_$($r[0]).err"
    "$(Get-Date -Format s) $Run $($r[0]) exit $($p.ExitCode)" | Add-Content "$logs\stage_b_eval.log"
}
