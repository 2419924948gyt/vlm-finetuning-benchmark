$ErrorActionPreference = 'Stop'

wsl -e bash -lc "cd /mnt/f/ai_algorithm_portfolio/vlm_finetune_benchmark && bash scripts/wsl_docker_run_ablations.sh"

Write-Host ''
Write-Host 'Training commands finished if no error was raised.'
Write-Host 'Next: run adapter evaluation for the produced checkpoint directories.'
