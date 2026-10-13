#!/usr/bin/env bash
# Laedt nur Metadaten, Splits und Overhead-Bilder (keine Side-Angle-Videos).
set -euo pipefail
DEST="${1:-data/nutrition5k}"
mkdir -p "$DEST"
for P in metadata dish_ids/splits imagery/realsense_overhead; do
  gsutil -m cp -r "gs://nutrition5k_dataset/nutrition5k_dataset/$P" "$DEST/"
done
