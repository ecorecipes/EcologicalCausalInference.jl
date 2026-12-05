#!/bin/sh
set -eu
BIN=".lake/build/bin/check_certificate"
n_valid=0
n_tampered=0
for f in fixtures/*-valid.json; do
    [ -f "$f" ] || continue
    echo "Checking valid fixture: $f"
    "$BIN" "$f"
    n_valid=$((n_valid + 1))
done
for f in fixtures/*-tampered.json; do
    [ -f "$f" ] || continue
    echo "Checking tampered fixture (expect reject): $f"
    if "$BIN" "$f"; then
        echo "ERROR: tampered fixture was unexpectedly accepted: $f" >&2
        exit 1
    fi
    n_tampered=$((n_tampered + 1))
done
if [ "$n_valid" -eq 0 ] || [ "$n_tampered" -eq 0 ]; then
    echo "ERROR: expected both valid and tampered fixtures (got valid=$n_valid, tampered=$n_tampered)" >&2
    exit 1
fi
echo "All $n_valid valid and $n_tampered tampered certificate fixtures verified ($((n_valid + n_tampered)) total)."
