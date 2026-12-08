#!/usr/bin/env bash
# Paid OpenRouter models that call tools, with 64K+ context, cheapest first: price per million tokens in / out.
curl -s https://openrouter.ai/api/v1/models | python3 -c "
import json,sys
rows=[]
for m in json.load(sys.stdin)['data']:
    p=m.get('pricing',{}); i=float(p.get('prompt',0))*1e6; o=float(p.get('completion',0))*1e6
    if i>0 and m.get('context_length',0)>=65536 and 'tools' in (m.get('supported_parameters') or []) and 'structured_outputs' in (m.get('supported_parameters') or []):
        rows.append((i*3.6+o*0.8, i, o, m['id']))
for cost,i,o,mid in sorted(rows)[:60]:
    print(f'\${cost:6.2f}/build  in \${i:5.2f}/M  out \${o:5.2f}/M  {mid}')
"
