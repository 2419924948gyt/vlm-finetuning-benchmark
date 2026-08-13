$ErrorActionPreference = 'Stop'

docker compose -f docker-compose.gpu.yml run --rm vlm-benchmark-shell python scripts/check_wsl_gpu.py --require-cuda
docker compose -f docker-compose.gpu.yml run --rm vlm-benchmark-shell python scripts/run_quality_gate.py

Write-Host ''
Write-Host 'Recommended from Windows PowerShell, using WSL Docker with the existing ModelScope cache:'
Write-Host 'powershell -ExecutionPolicy Bypass -File scripts\run_qwen_preflight_wsl.ps1'
Write-Host 'powershell -ExecutionPolicy Bypass -File scripts\run_qwen_eval_wsl.ps1'
Write-Host ''
Write-Host 'For manual Qwen base evaluation inside the GPU container after the model cache is mounted:'
Write-Host 'python scripts/run_qwen_benchmark_eval.py --run-id qwen_base_synthetic --input outputs/dataset/synthetic_change_vqa.jsonl --load-in-4bit'
Write-Host ''
Write-Host 'Existing adapter found on this workstation:'
Write-Host 'F:\ai_algorithm_portfolio\embodied_vla_simulator\outputs\qwen2_5_vl_3b_qlora\v2-20260606-145717\checkpoint-1'
Write-Host 'Adapter evaluation command:'
Write-Host 'python scripts/run_qwen_benchmark_eval.py --run-id qwen_adapter_existing_synthetic --input outputs/dataset/synthetic_change_vqa.jsonl --adapter-path /workspace/embodied_vla_simulator/outputs/qwen2_5_vl_3b_qlora/v2-20260606-145717/checkpoint-1 --load-in-4bit'
