# Evaluate the coverage experiment: stage_c_cov against stage_c_cov_ctrl (same pairs as every Stage C run).
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\eval_cov.ps1
# 1. emoji / fxemoji / Material test pairs, 8 samples + check
# 2. new emoji sets and MMSVG test pairs, greedy + check
# 3. the unfinished outputs of each run sorted by kind of loop (classify_unfinished.py)
$root = Split-Path -Parent $PSScriptRoot
$py = 'F:\Anaconda\envs\svgclean\python.exe'
Set-Location $root
$logs = 'results\eval_logs'
$out = "$logs\cov_eval.log"
"# $(Get-Date -Format s) start" | Set-Content $out
foreach ($run in @('stage_c_cov_ctrl', 'stage_c_cov')) {
    & powershell -NoProfile -ExecutionPolicy Bypass -File tools\eval_stage_c.ps1 -Run $run -Tokens data/tokens_inline -SamePairs
    & $py -u scripts\eval_model.py --ckpt "runs/$run/last.pt" --dirs data/tokens_inline/emoji_more --n 300 --samples 0 `
        --batch 12 --baselines identity 'inkscape:0.002' --tag new_sets *> "$logs\${run}_new_sets.log"
    & $py -u scripts\eval_model.py --ckpt "runs/$run/last.pt" --dirs data/tokens_inline/mmsvg --n 300 --samples 0 `
        --batch 8 --baselines identity 'inkscape:0.002' --tag mmsvg *> "$logs\${run}_mmsvg.log"
    "$(Get-Date -Format s) scored $run" | Add-Content $out
    & $py -u scripts\classify_unfinished.py --ckpt "runs/$run/last.pt" --set `
        "data/tokens_inline/emoji/test_designer.npz:results/eval/${run}_test_designer_last_designer/rows.csv" `
        "data/tokens_inline/emoji/test.npz:results/eval/${run}_test_last_emoji/rows.csv" `
        "data/tokens_inline/emoji_more/test.npz:results/eval/${run}_test_new_sets/rows.csv" `
        "data/tokens_inline/mmsvg/test.npz:results/eval/${run}_test_mmsvg/rows.csv" *> "$logs\${run}_loop_kinds.log"
    "$(Get-Date -Format s) loop kinds done for $run" | Add-Content $out
}
"$(Get-Date -Format s) done" | Add-Content $out
