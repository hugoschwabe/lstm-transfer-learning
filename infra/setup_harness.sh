#!/bin/bash
set -euo pipefail

# Always operate from the repository root (this script lives in infra/).
cd "$(dirname "$0")/.."

echo "========================================="
echo "  HARNESS LOCKDOWN - setup_harness.sh"
echo "========================================="

# 1. Generate cryptographic checksums for all infrastructure files
echo "[1/4] Generating cryptographic checksums..."
python3 -c "
import hashlib, json
checksums = {}
for f in ['autoresearch/evaluate.py', 'autoresearch/metrics.py', 'autoresearch/data.py', 'autoresearch/researcher.py', 'docs/program.md']:
    with open(f, 'rb') as fh:
        checksums[f] = hashlib.sha256(fh.read()).hexdigest()
with open('.harness_checksums.json', 'w') as fh:
    json.dump(checksums, fh, indent=4)
print('  Checksums:')
for f, h in checksums.items():
    print(f'    {f}: {h[:16]}...')
"
echo "  -> .harness_checksums.json written"

# 2. Lock all infrastructure files read-only
echo "[2/4] Locking infrastructure files read-only..."
chmod 444 autoresearch/evaluate.py autoresearch/metrics.py autoresearch/data.py autoresearch/researcher.py docs/program.md .harness_checksums.json
echo "  -> evaluate.py, metrics.py, data.py, researcher.py, program.md, .harness_checksums.json: 444 (read-only)"

# 3. Ensure writable directories exist
echo "[3/4] Creating writable directories..."
mkdir -p results/history results/logs results/models
chmod 755 results results/history results/logs results/models
echo "  -> results/, results/history/, results/logs/, results/models/: 755 (writable)"

# 4. strategy.py remains writable
echo "[4/4] strategy.py remains writable..."
chmod 644 autoresearch/strategy.py
echo "  -> autoresearch/strategy.py: 644 (writable)"

echo ""
echo "========================================="
echo "  HARNESS LOCKED"
echo "========================================="
echo ""
echo "  Only autoresearch/strategy.py is writable."
echo "  Infrastructure files are integrity-protected."
echo ""
echo "  To unlock (e.g., for upgrades):"
echo "    chmod 644 autoresearch/evaluate.py autoresearch/metrics.py autoresearch/data.py autoresearch/researcher.py docs/program.md .harness_checksums.json"
echo "========================================="
