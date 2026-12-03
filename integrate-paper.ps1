# Start the single-paper agent with a UTF-8 Python process.
$previousCostMap = $env:LITELLM_LOCAL_MODEL_COST_MAP
Push-Location -LiteralPath $PSScriptRoot
try {
    if (-not $previousCostMap) {
        $env:LITELLM_LOCAL_MODEL_COST_MAP = 'True'
    }
    $paperArguments = $args
    if ($paperArguments.Count -eq 0 -or ($paperArguments.Count -eq 1 -and $paperArguments[0] -eq '--fresh')) {
        $paperArguments = @((Read-Host 'arXiv paper URL')) + $paperArguments
    }
    if ($paperArguments.Count -ge 2 -and $paperArguments[0] -eq 'review') {
        $reviewArguments = $paperArguments[1..($paperArguments.Count - 1)]
        python -X utf8 -B -m research_agent review @reviewArguments
    } else {
        python -X utf8 -B -m research_agent integrate @paperArguments
    }
    $agentExit = $LASTEXITCODE
} finally {
    $env:LITELLM_LOCAL_MODEL_COST_MAP = $previousCostMap
    Pop-Location
}
exit $agentExit
