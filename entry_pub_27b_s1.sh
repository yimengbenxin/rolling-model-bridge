#!/bin/bash
set -euo pipefail
export PUB_MODEL=27b
export RUN_ARENA=1
export PUB_MAX_CONTEXT_CHARS=800000
export PUB_FETCH_TARGETS="mab_cr personamem_v2"
export PUB_TASKS="otome_chatter|otome_chatter||||128|0|1;mab_cr|memory_agent_bench|/content/pubdata/mab_cr.jsonl|$PWD/pubbench_assets/subset_mab_cr_64k.json||64|0|1;personamem_v2|personamem_v2|/content/pubdata/personamem_v2|$PWD/pubbench_assets/subset_persona_mem_v2_128k_40.json|10|32|0|2"
exec bash "$PWD/entry_colab_pubbench.sh"
