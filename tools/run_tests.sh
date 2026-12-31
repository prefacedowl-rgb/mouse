#!/bin/sh
# Runs the test files side by side, a few at a time, which is much faster. Any extra words go to pytest.
# The live tests measure speed, so they run alone afterwards.
cd "$(dirname "$0")/.." || exit 1
folder=$(mktemp -d)
export folder
jobs() {  # test files: a name to show, the file, and which of its tests: every second one, starting at 0 or 1
  for file in tests/test_*.py; do
    name=$(basename "$file" .py)
    case $name in
      test_live | test_go_live | test_live_voice | test_solid_screens) ;;
      test_app | test_cutout | test_face_screen | test_moods_screen | test_export_screen | test_real_screen | test_mouth_set_screen) echo "$name-1 $file 0"; echo "$name-2 $file 1" ;;  # these wait for a real window or the model
      *) echo "$name $file -" ;;
    esac
  done
}
run='log=$1; file=$2; half=$3; shift 3; [ "$half" = - ] && half=
MOUSE_TEST_HALF=$half .venv/bin/python -m pytest -q -p no:cacheprovider "$file" "$@" >"$folder/$log" 2>&1 || touch "$folder/failed"'
jobs | xargs -P 8 -L 1 sh -c 'run=$1; shift; words=$1; shift; eval "set -- \"\$@\" $words"; eval "$run"' sh "$run" "$*"
for name in test_live test_go_live test_live_voice test_solid_screens; do sh -c "$run" sh "$name" "tests/$name.py" - "$@"; done
status=0
for log in "$folder"/test_*; do echo "$(basename "$log"): $(tail -n 1 "$log")"; done
if [ -e "$folder/failed" ]; then grep -hE '^(E  |FAILED|ERROR)' "$folder"/test_*; status=1; fi
rm -rf "$folder"
exit $status
