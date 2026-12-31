#!/usr/bin/env bash
# Download target structures from the RCSB PDB.
set -euo pipefail
mkdir -p data/targets
for pdb in 1YCR 4ZQK; do
  if [ ! -s "data/targets/${pdb}.pdb" ]; then
    echo "fetching ${pdb}"
    curl -sSfL -o "data/targets/${pdb}.pdb" \
      "https://files.rcsb.org/download/${pdb}.pdb"
  fi
done
echo "targets ready:"; ls -la data/targets
