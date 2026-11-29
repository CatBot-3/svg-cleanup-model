# Evaluate the more-designs experiment's selected model (stage_c_more, lowest validation NLL at step 20,000; the
# validation panel itself is in results/eval/stage_c_more*_val_best_panel512).
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\eval_more.ps1
# 1. emoji / fxemoji / Material test pairs, 8 samples + check, the same pairs as every Stage C run
# 2. new emoji sets and MMSVG test pairs, greedy + check, the same pairs stage_c_cov was scored on
# 3. the reserved final split (never-used designs from data/tokens_inline/more), read once, 8 samples + check
$root = Split-Path -Parent $PSScriptRoot
$py = 'F:\Anaconda\envs\svgclean\python.exe'
Set-Location $root
$logs = 'results\eval_logs'
$out = "$logs\more_eval.log"
$run = 'stage_c_more'
"# $(Get-Date -Format s) start" | Set-Content $out
& powershell -NoProfile -ExecutionPolicy Bypass -File tools\eval_stage_c.ps1 -Run $run -Tokens data/tokens_inline -SamePairs
"$(Get-Date -Format s) emoji, designer, material done" | Add-Content $out
& $py -u scripts\eval_model.py --ckpt "runs/$run/last.pt" --dirs data/tokens_inline/emoji_more --n 300 --samples 0 `
    --batch 12 --baselines identity 'inkscape:0.002' --tag new_sets `
    --pairs-from results/eval/stage_c_cov_test_new_sets/rows.csv *> "$logs\${run}_new_sets.log"
"$(Get-Date -Format s) new sets done" | Add-Content $out
& $py -u scripts\eval_model.py --ckpt "runs/$run/last.pt" --dirs data/tokens_inline/mmsvg --n 300 --samples 0 `
    --batch 8 --baselines identity 'inkscape:0.002' --tag mmsvg `
    --pairs-from results/eval/stage_c_cov_test_mmsvg/rows.csv *> "$logs\${run}_mmsvg.log"
"$(Get-Date -Format s) mmsvg done" | Add-Content $out
& $py -u scripts\eval_model.py --ckpt "runs/$run/last.pt" --split final --n 300 --samples 8 --batch 8 `
    --baselines identity oracle 'inkscape:0.002' 'rdp_schneider:1.0' --tag once *> "$logs\${run}_final.log"
"$(Get-Date -Format s) final split done" | Add-Content $out
"$(Get-Date -Format s) done" | Add-Content $out
