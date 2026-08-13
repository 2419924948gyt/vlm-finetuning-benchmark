$ErrorActionPreference = 'Stop'

wsl -e bash -lc "cd /mnt/f/ai_algorithm_portfolio/vlm_finetune_benchmark && bash scripts/wsl_docker_qwen_preflight.sh"
