# Rest of tools\eval_more.ps1 after its emoji run, with smaller decoding batches.
# On 2026-11-28 the emoji run of eval_more.ps1 took 3 h 15 min to sample (stage_c_cov's took 28 min) because the
# process held 7.6 GB of the 8 GB card and spilled another 6.3 GB into shared system memory. --batch 12 samples
# 2 drawings x 8 at a time instead of 6 x 8. Batch size changes speed, not results.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\eval_more_rest.ps1
$root = Split-Path -Parent $PSScriptRoot
$py = 'F:\Anaconda\envs\svgclean\python.exe'
Set-Location $root
$logs = 'results\eval_logs'
$out = "$logs\more_eval.log"
$run = 'stage_c_more'
$common = @('-u', 'scripts\eval_model.py', '--ckpt', "runs\$run\last.pt", '--n', '300', '--samples', '8', '--batch', '12',
            '--workers', '9', '--baselines', 'identity', 'oracle', 'inkscape:0.002', 'rdp_schneider:1.0', 'vtracer:3')
"$(Get-Date -Format s) rest started (designer, material, new sets, mmsvg, final; --batch 12 or less)" | Add-Content $out
& $py @common --dirs data/tokens_inline/emoji --split test_designer --tag last_designer `
    --pairs-from results/eval/stage_c_emoji_flat_warm_test_designer_last_designer/rows.csv *> "$logs\${run}_last_designer.log"
"$(Get-Date -Format s) designer done" | Add-Content $out
& $py @common --dirs data/tokens_inline/material --tag last_material `
    --pairs-from results/eval/stage_b_icons_aug_test_last_material/rows.csv *> "$logs\${run}_last_material.log"
"$(Get-Date -Format s) material done" | Add-Content $out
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
