#!/bin/sh
# Runs the test files side by side, which is much faster. Any extra words go to pytest.
cd "$(dirname "$0")/.." || exit 1
folder=$(mktemp -d)
for file in tests/test_*.py; do
  name=$(basename "$file" .py)
  (.venv/bin/python -m pytest -q -p no:cacheprovider "$file" "$@" >"$folder/$name" 2>&1 || touch "$folder/failed") &
done
wait
status=0
for log in "$folder"/test_*; do echo "$(basename "$log"): $(tail -n 1 "$log")"; done
if [ -e "$folder/failed" ]; then grep -hE '^(E  |FAILED|ERROR)' "$folder"/test_*; status=1; fi
rm -rf "$folder"
exit $status
