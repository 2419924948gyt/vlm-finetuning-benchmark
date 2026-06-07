#!/usr/bin/env bash
set -euo pipefail

python scripts/generate_sample_assets.py
python run_demo.py
python app.py
