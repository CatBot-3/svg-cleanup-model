# Evaluate the runaway experiment: stage_c_mmsvg_fix against stage_c_mmsvg_ctrl.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\eval_fix.ps1
# 1. count-head calibration on val (how often the decoding caps would cut a correct output)
# 2. both runs on the emoji / fxemoji / Material test pairs every Stage C run was scored on (8 samples + check)
# 3. both runs on the new emoji sets and MMSVG test pairs (greedy + check)
# 4. the fix run again without the count caps, on fxemoji, the new sets and MMSVG (greedy), to tell the
#    caps apart from what training changed
$root = Split-Path -Parent $PSScriptRoot
$py = 'F:\Anaconda\envs\svgclean\python.exe'
Set-Location $root
$logs = 'results\eval_logs'
$out = "$logs\fix_eval.log"
"# $(Get-Date -Format s) start" | Set-Content $out
& $py -u scripts\calibrate_counts.py --ckpt runs/stage_c_mmsvg_fix/last.pt --n 3000 *> "$logs\fix_calibration.log"
"$(Get-Date -Format s) calibration done" | Add-Content $out
foreach ($run in @('stage_c_mmsvg_ctrl', 'stage_c_mmsvg_fix')) {
    & powershell -NoProfile -ExecutionPolicy Bypass -File tools\eval_stage_c.ps1 -Run $run -Tokens data/tokens_inline -SamePairs
    "$(Get-Date -Format s) old test sets done for $run" | Add-Content $out
    & $py -u scripts\eval_model.py --ckpt "runs/$run/last.pt" --dirs data/tokens_inline/emoji_more --n 300 --samples 0 `
        --batch 12 --baselines identity 'inkscape:0.002' --tag new_sets *> "$logs\${run}_new_sets.log"
    & $py -u scripts\eval_model.py --ckpt "runs/$run/last.pt" --dirs data/tokens_inline/mmsvg --n 300 --samples 0 `
        --batch 8 --baselines identity 'inkscape:0.002' --tag mmsvg *> "$logs\${run}_mmsvg.log"
    "$(Get-Date -Format s) new sets and mmsvg done for $run" | Add-Content $out
}
$nc = @('--no-count-limits', '--samples', '0', '--baselines', 'identity')
& $py -u scripts\eval_model.py --ckpt runs/stage_c_mmsvg_fix/last.pt --dirs data/tokens_inline/emoji --split test_designer `
    --pairs-from results/eval/stage_c_emoji_flat_warm_test_designer_last_designer/rows.csv --tag designer_nocap @nc *> "$logs\fix_designer_nocap.log"
& $py -u scripts\eval_model.py --ckpt runs/stage_c_mmsvg_fix/last.pt --dirs data/tokens_inline/emoji_more --n 300 --batch 12 `
    --tag new_sets_nocap @nc *> "$logs\fix_new_sets_nocap.log"
& $py -u scripts\eval_model.py --ckpt runs/stage_c_mmsvg_fix/last.pt --dirs data/tokens_inline/mmsvg --n 300 --batch 8 `
    --tag mmsvg_nocap @nc *> "$logs\fix_mmsvg_nocap.log"
"$(Get-Date -Format s) done" | Add-Content $out
