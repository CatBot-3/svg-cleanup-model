# More-designs experiment: the control (stage_c_more_ctrl), then stage_c_more, one after the other.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_more_experiment.ps1
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
foreach ($name in @('stage_c_more_ctrl', 'stage_c_more')) {
    & powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_stage_b.ps1 -TrainOnly `
        -Config "configs\$name.toml" -Name $name
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
