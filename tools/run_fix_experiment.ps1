# The runaway-output experiment: the control run, then the run with the three changes, one after the
# other (the 8 GB card fits one at a time). Each resumes from its own last.pt if restarted.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_fix_experiment.ps1
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
foreach ($name in @('stage_c_mmsvg_ctrl', 'stage_c_mmsvg_fix')) {
    & powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_stage_b.ps1 -TrainOnly `
        -Config "configs\$name.toml" -Name $name
}
