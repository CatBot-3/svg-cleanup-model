# The crawl rule (model.CRAWL_LIMIT) is decoding only: score stage_c_mmsvg_ctrl with it on the pairs it was
# scored on without it (tools\eval_fix.ps1), greedy + check.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\eval_crawl.ps1
$root = Split-Path -Parent $PSScriptRoot
$py = 'F:\Anaconda\envs\svgclean\python.exe'
Set-Location $root
$logs = 'results\eval_logs'
$ck = 'runs/stage_c_mmsvg_ctrl/last.pt'
$b = @('--samples', '0', '--baselines', 'identity', '--crawl-limit', '16')
"# $(Get-Date -Format s) start" | Set-Content "$logs\crawl_eval.log"
& $py -u scripts\eval_model.py --ckpt $ck --dirs data/tokens_inline/emoji --split test_designer `
    --pairs-from results/eval/stage_c_emoji_flat_warm_test_designer_last_designer/rows.csv --tag designer_crawl @b *> "$logs\ctrl_designer_crawl.log"
& $py -u scripts\eval_model.py --ckpt $ck --dirs data/tokens_inline/emoji `
    --pairs-from results/eval/stage_c_emoji_flat_warm_test_last_emoji/rows.csv --tag emoji_crawl @b *> "$logs\ctrl_emoji_crawl.log"
& $py -u scripts\eval_model.py --ckpt $ck --dirs data/tokens_inline/emoji_more --n 300 --batch 12 --tag new_sets_crawl @b *> "$logs\ctrl_new_sets_crawl.log"
& $py -u scripts\eval_model.py --ckpt $ck --dirs data/tokens_inline/mmsvg --n 300 --batch 8 --tag mmsvg_crawl @b *> "$logs\ctrl_mmsvg_crawl.log"
"$(Get-Date -Format s) done" | Add-Content "$logs\crawl_eval.log"
