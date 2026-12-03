#!/bin/bash
# Ready-to-train train/test sets and the raw test set (needs rtt_files.txt).
# bash download_rtt_plain.sh [DEST]

set -u
DEST=${1:-$HOME/ai4arctic_rtt}
LIST="$(cd "$(dirname "$0")" && pwd)/rtt_files.txt"
[ -f "$LIST" ] || { echo "rtt_files.txt not found next to this script"; exit 1; }
mkdir -p "$DEST/rtt_train" "$DEST/rtt_test" "$DEST/raw_test"
echo "Destination: $DEST   files listed: $(wc -l < "$LIST")"
df -h "$DEST" | tail -1

fetch() {
    set=$1; name=$2; id=$3; md5=$4
    f="$DEST/$set/$name"
    [ -f "$f.done" ] && return 0
    for try in 1 2 3 4 5 6; do
        curl -4 -sSL --fail -C - --connect-timeout 60 --speed-limit 50000 --speed-time 120 -o "$f" "https://ndownloader.figshare.com/files/$id" && break
        sleep $((try * 15))
    done
    if [ "$(md5sum "$f" | awk '{print $1}')" = "$md5" ]; then
        touch "$f.done"; echo "[ok] $set/$name"
    else
        echo "[FAIL] $set/$name md5 mismatch - deleted, rerun to retry"; rm -f "$f"
    fi
}
export -f fetch; export DEST

sort -k1,1 "$LIST" | xargs -P 16 -L 1 bash -c 'fetch "$0" "$1" "$2" "$3"'

echo "---"
for s in rtt_train rtt_test raw_test; do
    echo "$s: $(ls "$DEST/$s"/*.done 2>/dev/null | wc -l) / $(grep -c "^$s " "$LIST") files done"
done
du -sh "$DEST"/*
