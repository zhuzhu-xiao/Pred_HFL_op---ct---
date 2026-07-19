$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

function Invoke-Python {
    param([Parameter(Mandatory = $true)][string[]]$PyArgs)
    & py @PyArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code $LASTEXITCODE`: py $($PyArgs -join ' ')"
    }
}

$resultRoot = "results/paper_v2/development_round11_corrected_ppo"
$configPath = "development_config_round11.yaml"

Invoke-Python -PyArgs @(
    "run_paper_study.py",
    "--config", $configPath,
    "--output", $resultRoot,
    "--algorithms", "dual,single_joint,single",
    "--train-seeds", "305",
    "--evaluation-seeds", "24000:24012",
    "--evaluation-label", "development",
    "--workers", "3"
)

Invoke-Python -PyArgs @(
    "check_convergence.py",
    "--input", "$resultRoot/all_checkpoint_evaluation.csv",
    "--output", "$resultRoot/convergence_report.csv"
)

Invoke-Python -PyArgs @(
    "counterfactual_response.py",
    "--config", $configPath,
    "--models-root", $resultRoot,
    "--algorithm", "dual",
    "--train-seeds", "305",
    "--output", "$resultRoot/counterfactual_response.csv"
)

Invoke-Python -PyArgs @(
    "plot_development_round.py",
    "--root", $resultRoot
)

Write-Host "Development round 11 completed: $resultRoot"
