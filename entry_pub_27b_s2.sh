#!/bin/bash
set -euo pipefail
export PUB_MODEL=27b
export RUN_ARENA=0
export PUB_MAX_CONTEXT_CHARS=800000
export PUB_FETCH_TARGETS="longmemeval_s personamem_v2"
export PUB_TASKS="locomo|locomo|$PWD/pubbench_assets/locomo10.json||4|64|0|1;longmemeval_s|longmemeval_s|/content/pubdata/longmemeval_s_cleaned.json|$PWD/pubbench_assets/subset_longmemeval_s_sub30.json||128|0|1;personamem_v2|personamem_v2|/content/pubdata/personamem_v2|$PWD/pubbench_assets/subset_persona_mem_v2_128k_40.json|10|32|1|2"
exec bash "$PWD/entry_colab_pubbench.sh"
