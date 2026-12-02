#!/bin/bash
set -euo pipefail
export PUB_MODEL=4b
export RUN_ARENA="${RUN_ARENA:-0}"
export PUB_MAX_CONTEXT_CHARS=800000
export PUB_FETCH_TARGETS="mab_cr personamem_v2 longmemeval_s"
export PUB_TASKS="otome_chatter|otome_chatter||||256|0|1;locomo|locomo|$PWD/pubbench_assets/locomo10.json||4|256|0|1;mab_cr|memory_agent_bench|/content/pubdata/mab_cr.jsonl|$PWD/pubbench_assets/subset_mab_cr_32k.json||256|0|2;personamem_v2|personamem_v2|/content/pubdata/personamem_v2|$PWD/pubbench_assets/subset_persona_mem_v2_128k_40.json|10|256|0|2;longmemeval_s|longmemeval_s|/content/pubdata/longmemeval_s_cleaned.json|$PWD/pubbench_assets/subset_longmemeval_s_sub18.json||256|0|2"
exec bash "$PWD/entry_colab_pubbench.sh"
