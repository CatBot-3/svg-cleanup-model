# Matched control for the stage_c_more test comparison. Both arms start from stage_c_cov and train 20,000 more
# steps; only stage_c_more sees the 43,120 extra drawings. Against stage_c_cov, stage_c_more is better on MMSVG
# (model alone 52.7% vs 47.7% near-exact on 298 shared pairs) and lower on the newer emoji sets; this scores the
# control (best checkpoint, step 18,000, chosen on validation like stage_c_more's) on the same pairs, greedy + check,
# so the extra data can be told apart from the extra training. Waits for tools\eval_more_rest.ps1 to finish first.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\eval_more_ctrl.ps1
$root = Split-Path -Parent $PSScriptRoot
$py = 'F:\Anaconda\envs\svgclean\python.exe'
Set-Location $root
$logs = 'results\eval_logs'
$out = "$logs\more_eval.log"
$run = 'stage_c_more_ctrl'
while (-not (Select-String -Path $out -Pattern '^\S+ done$' -Quiet)) { Start-Sleep 60 }
"$(Get-Date -Format s) control started (mmsvg, new sets)" | Add-Content $out
& $py -u scripts\eval_model.py --ckpt "runs/$run/best.pt" --dirs data/tokens_inline/mmsvg --n 300 --samples 0 `
    --batch 8 --baselines identity 'inkscape:0.002' --tag mmsvg `
    --pairs-from results/eval/stage_c_cov_test_mmsvg/rows.csv *> "$logs\${run}_mmsvg.log"
"$(Get-Date -Format s) control mmsvg done" | Add-Content $out
& $py -u scripts\eval_model.py --ckpt "runs/$run/best.pt" --dirs data/tokens_inline/emoji_more --n 300 --samples 0 `
    --batch 12 --baselines identity 'inkscape:0.002' --tag new_sets `
    --pairs-from results/eval/stage_c_cov_test_new_sets/rows.csv *> "$logs\${run}_new_sets.log"
"$(Get-Date -Format s) control new sets done" | Add-Content $out
"$(Get-Date -Format s) control done" | Add-Content $out

