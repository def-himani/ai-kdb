#!/usr/bin/env bash
# Lists free OpenRouter models that support tool calling and have at least 32K context.
curl -s https://openrouter.ai/api/v1/models | python3 -c "
import json,sys
for m in json.load(sys.stdin)['data']:
    if m['id'].endswith(':free') and m.get('context_length',0)>=32768 and 'tools' in (m.get('supported_parameters') or []):
        print(m['context_length'], m['id'])" | sort -rn
