# Coverage experiment: the control (stage_c_cov_ctrl), then stage_c_cov, one after the other.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_cov_experiment.ps1
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
foreach ($name in @('stage_c_cov_ctrl', 'stage_c_cov')) {
    & powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_stage_b.ps1 -TrainOnly `
        -Config "configs\$name.toml" -Name $name
}
