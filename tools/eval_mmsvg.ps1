# Evaluate stage_c_mmsvg (stage_c_emoji_more + MMSVG illustrations) against stage_c_emoji_more.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\eval_mmsvg.ps1
# 1. the emoji / fxemoji / Material test pairs every Stage C run was scored on (8 samples + check)
# 2. the new emoji sets' test pairs (greedy + check), as stage_c_emoji_more was scored
# 3. MMSVG test illustrations, both models (greedy + check)
# 4. traced input judged by rendering (traced_report.py) on the emoji, fxemoji and MMSVG rows
$root = Split-Path -Parent $PSScriptRoot
$py = 'F:\Anaconda\envs\svgclean\python.exe'
Set-Location $root
$logs = 'results\eval_logs'
$out = "$logs\mmsvg_eval.log"
"# $(Get-Date -Format s) start" | Set-Content $out
& powershell -NoProfile -ExecutionPolicy Bypass -File tools\eval_stage_c.ps1 -Run stage_c_mmsvg -Tokens data/tokens_inline -SamePairs
"$(Get-Date -Format s) old test sets done" | Add-Content $out
& $py -u scripts\eval_model.py --ckpt runs/stage_c_mmsvg/last.pt --dirs data/tokens_inline/emoji_more --n 300 --samples 0 `
    --batch 12 --baselines identity 'inkscape:0.002' --tag new_sets *> "$logs\stage_c_mmsvg_new_sets.log"
"$(Get-Date -Format s) new emoji sets done" | Add-Content $out
foreach ($run in @('stage_c_mmsvg', 'stage_c_emoji_more')) {
    & $py -u scripts\eval_model.py --ckpt "runs/$run/last.pt" --dirs data/tokens_inline/mmsvg --n 300 --samples 0 `
        --batch 8 --baselines identity 'inkscape:0.002' --tag mmsvg *> "$logs\${run}_mmsvg.log"
    "$(Get-Date -Format s) mmsvg test done for $run" | Add-Content $out
}
& $py -u scripts\traced_report.py results/eval/stage_c_mmsvg_test_last_emoji/rows.csv `
    results/eval/stage_c_mmsvg_test_designer_last_designer/rows.csv results/eval/stage_c_mmsvg_test_mmsvg/rows.csv `
    results/eval/stage_c_emoji_more_test_mmsvg/rows.csv *> "$logs\mmsvg_traced_report.log"
"$(Get-Date -Format s) done" | Add-Content $out
