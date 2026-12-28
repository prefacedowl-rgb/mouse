#!/bin/sh
# Runs the test files side by side, which is much faster. Any extra words go to pytest.
cd "$(dirname "$0")/.." || exit 1
folder=$(mktemp -d)
run() {  # name, file, and which of its tests: every second one, starting at 0 or 1
  log=$1; file=$2; half=$3; shift 3
  (MOUSE_TEST_HALF=$half .venv/bin/python -m pytest -q -p no:cacheprovider "$file" "$@" >"$folder/$log" 2>&1 || touch "$folder/failed") &
}
for file in tests/test_*.py; do
  name=$(basename "$file" .py)
  case $name in
    test_app | test_face_screen | test_moods_screen | test_export_screen) run "$name-1" "$file" 0 "$@"; run "$name-2" "$file" 1 "$@" ;;  # these wait for a real window
    *) run "$name" "$file" "" "$@" ;;
  esac
done
wait
status=0
for log in "$folder"/test_*; do echo "$(basename "$log"): $(tail -n 1 "$log")"; done
if [ -e "$folder/failed" ]; then grep -hE '^(E  |FAILED|ERROR)' "$folder"/test_*; status=1; fi
rm -rf "$folder"
exit $status
