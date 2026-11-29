#!/usr/bin/env bash

set -euo pipefail

# 无论从哪个目录调用，都统一在项目根目录运行。
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

python -m aislant_minimind.model.lora.convert_to_peft \
    --adapter_path outputs/simple_full_sft/adapters/simple_lora_medical \
    --output_dir outputs/simple_full_sft/adapters/simple_lora_medical_peft \
    "$@"
