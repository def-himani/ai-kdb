#!/usr/bin/env bash
# Downloads the 31 library papers at the exact arXiv versions the project page links,
# saved as kdb/papers/<arxiv-id>.pdf. Do not use any other version: okf-ground would fail.
# Run from the repository root:  bash scripts/get_papers.sh
set -euo pipefail
mkdir -p kdb/papers
PAPERS="
2112.03227v4 2212.06817v2 2304.13705v1 2308.12952v3 2303.04137v5 2306.03310v2
2310.08864v9 2307.15818v1 2411.19650v1 2403.12945v2 2405.12213v2 2406.09246v3
2410.07864v2 2412.14058v4 2405.05941v1 2409.12514v5 2412.10345v3 2410.24164v4
2503.22020v1 2503.19757v2 2501.09747v1 2503.14734v2 2504.19854v1 2502.19645v2
2505.19789v4 2509.09674v1 2506.01844v1 2501.15830v5 2505.06111v3 2504.16054v1
2510.13626v3
"
for p in $PAPERS; do
  id="${p%v*}"
  out="kdb/papers/${id}.pdf"
  if [ -s "$out" ]; then echo "have  $out"; continue; fi
  echo "fetch $p"
  ok=0
  for try in 1 2 3 4 5; do
    if curl -fsSL --http1.1 --retry 3 --retry-all-errors -o "$out.part" "https://arxiv.org/pdf/${p}" \
       && head -c 4 "$out.part" | grep -q '%PDF'; then
      mv "$out.part" "$out"; ok=1; break
    fi
    echo "  retry $try for $p"; rm -f "$out.part"; sleep 5
  done
  [ "$ok" = 1 ] || { echo "FAILED: $p (run the script again to resume)"; exit 1; }
  sleep 3   # be polite to arXiv
done
echo "done: $(ls kdb/papers/*.pdf | wc -l) PDFs (expect 31)"
