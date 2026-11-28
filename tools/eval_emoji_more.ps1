# Evaluate stage_c_emoji_more (45M + Noto v1, EmojiOne v1, OpenMoji) against stage_c_emoji_flat_inline.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\eval_emoji_more.ps1
# 1. the old emoji / fxemoji / Material test pairs (eval_stage_c.ps1 -SamePairs)
# 2. the new sets' test emoji, for both models (greedy + check)
# 3. teacher-forced accuracy by source and input length on the old emoji (train/val gap)
# 4. colour breakdown on emoji test and fxemoji
$root = Split-Path -Parent $PSScriptRoot
$py = 'F:\Anaconda\envs\svgclean\python.exe'
Set-Location $root
$logs = 'results\eval_logs'
$out = "$logs\emoji_more_eval.log"
"# $(Get-Date -Format s) start" | Set-Content $out
& powershell -NoProfile -ExecutionPolicy Bypass -File tools\eval_stage_c.ps1 -Run stage_c_emoji_more -Tokens data/tokens_inline -SamePairs
"$(Get-Date -Format s) old test sets done" | Add-Content $out
foreach ($run in @('stage_c_emoji_more', 'stage_c_emoji_flat_inline')) {
    & $py -u scripts\eval_model.py --ckpt "runs/$run/last.pt" --dirs data/tokens_inline/emoji_more --n 300 --samples 0 `
        --batch 12 --baselines identity 'inkscape:0.002' --tag new_sets *> "$logs\${run}_new_sets.log"
    "$(Get-Date -Format s) new sets done for $run" | Add-Content $out
}
& $py -u scripts\loss_by_source.py --ckpt runs/stage_c_emoji_more/last.pt --dirs data/tokens_inline/emoji `
    --sources synthetic vtracer --length-bins 512 1024 1536 --n 400 --batch 16 *> "$logs\emoji_more_length.log"
"$(Get-Date -Format s) length check done" | Add-Content $out
& $py -u scripts\colour_check.py --ckpt runs/stage_c_emoji_more/last.pt --dirs data/tokens_inline/emoji --n 300 *> "$logs\emoji_more_colour_test.log"
& $py -u scripts\colour_check.py --ckpt runs/stage_c_emoji_more/last.pt --dirs data/tokens_inline/emoji --split test_designer --n 300 *> "$logs\emoji_more_colour_designer.log"
"$(Get-Date -Format s) done" | Add-Content $out
