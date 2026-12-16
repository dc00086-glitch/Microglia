#!/usr/bin/env bash
#
# Gather everything needed to find the last Sholl disagreement, in one go.
#
#   bash tools/collect_sholl_evidence.sh
#
# It runs Fiji headless to export SNT's own Sholl profiles for one image,
# copies the mask and soma of the worst disagreeing cells beside them, and
# puts the lot in one folder on the Desktop ready to send.
#
# Why Fiji at all: the remaining disagreement can only be seen by lining a
# Python profile up against SNT's radius by radius, and only Fiji can
# produce SNT's. Everything structural on that path has already been read
# against SNT's source and matches, so reading further is spent.
#
# Override any of these from the environment if the defaults are wrong:
#   OUTPUT_DIR  the MMPS Output folder
#   IMAGE       which image to export profiles for
#   CELLS       space-separated soma ids whose mask and soma to copy
#   FIJI        path to the Fiji application

set -uo pipefail

OUTPUT_DIR="${OUTPUT_DIR:-/Volumes/Expansion/CCI Young Rat NL1 Study Data/Raw Data/TREM2 IBA1 Cortex CCI 63x/1d/Output}"
IMAGE="${IMAGE:-YR_13-1_V_1d__Slice_2}"
CELLS="${CELLS:-soma_1111_929 soma_791_521 soma_802_1105}"
PIXEL_SIZE="${PIXEL_SIZE:-0.104}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$HERE/fiji_sholl_profile_export.py"
DEST="$HOME/Desktop/sholl_evidence_$(date +%Y-%m-%d_%H%M)"

echo "========================================================"
echo "Output folder : $OUTPUT_DIR"
echo "Image         : $IMAGE"
echo "Cells to copy : $CELLS"
echo "Collecting to : $DEST"
echo "========================================================"
echo

if [ ! -d "$OUTPUT_DIR/masks" ]; then
  echo "ERROR: no masks/ folder in the Output folder above." >&2
  echo "Set OUTPUT_DIR to the MMPS Output folder and run again." >&2
  exit 2
fi
if [ ! -f "$SCRIPT" ]; then
  echo "ERROR: $SCRIPT is missing. Run git pull first." >&2
  exit 2
fi

mkdir -p "$DEST"

# ---- 1. the mask and soma of the cells we want to diff -----------------
echo "1. Copying the masks and somas"
copied=0
for cell in $CELLS; do
  for f in "$OUTPUT_DIR/masks/${IMAGE}_${cell}_area"*_mask.tif; do
    [ -e "$f" ] || continue
    cp "$f" "$DEST/" && copied=$((copied + 1))
  done
  soma="$OUTPUT_DIR/somas/${IMAGE}_${cell}_soma.tif"
  if [ -e "$soma" ]; then
    cp "$soma" "$DEST/" && copied=$((copied + 1))
  else
    echo "   (no soma file for $cell)"
  fi
done
echo "   $copied file(s)"
echo

# ---- 2. SNT's own profiles, from headless Fiji -------------------------
echo "2. Exporting SNT's profiles with Fiji"
if [ -z "${FIJI:-}" ]; then
  for cand in /Applications/Fiji.app /Applications/Fiji*.app "$HOME/Applications/Fiji.app" \
              "$HOME/Desktop/Fiji.app" /Applications/ImageJ.app; do
    if [ -d "$cand" ]; then FIJI="$cand"; break; fi
  done
fi

LAUNCHER=""
if [ -n "${FIJI:-}" ]; then
  for exe in "$FIJI/Contents/MacOS/ImageJ-macosx" "$FIJI/Contents/MacOS/fiji-macos" \
             "$FIJI/Contents/MacOS/ImageJ-macosx-java8" "$FIJI/ImageJ-macosx"; do
    if [ -x "$exe" ]; then LAUNCHER="$exe"; break; fi
  done
fi

if [ -z "$LAUNCHER" ]; then
  echo "   Could not find Fiji automatically."
  echo "   Either set FIJI=/Applications/Fiji.app and run this again, or do"
  echo "   this part by hand: open $SCRIPT"
  echo "   in Fiji's Script Editor (Language: Python/Jython), set"
  echo "       IMAGE_NAME = \"$IMAGE\""
  echo "   and press Run."
else
  echo "   Using $LAUNCHER"
  MMPS_OUTPUT_DIR="$OUTPUT_DIR" MMPS_IMAGE_NAME="$IMAGE" MMPS_PIXEL_SIZE="$PIXEL_SIZE" \
    "$LAUNCHER" --ij2 --headless --console --run "$SCRIPT" 2>&1 | tail -40
  echo "   (Fiji exited $?)"
fi
echo

PROFILES="$OUTPUT_DIR/sholl_profiles_for_comparison"
if [ -d "$PROFILES" ]; then
  n=$(ls -1 "$PROFILES"/*_profile.csv 2>/dev/null | wc -l | tr -d ' ')
  raw=$(ls -1 "$PROFILES"/*_profile_raw.csv 2>/dev/null | wc -l | tr -d ' ')
  n="${n:-0}"; raw="${raw:-0}"
  if [ "$n" != "0" ]; then
    mkdir -p "$DEST/snt_profiles"
    cp "$PROFILES"/*.csv "$DEST/snt_profiles/" 2>/dev/null
    echo "   $n SNT profile(s) copied, $raw of them with the untrimmed radius list"
    if [ "$raw" = "0" ]; then
      echo "   NOTE: no *_profile_raw.csv. Those are the files that say which"
      echo "   radii SNT actually sampled, so run git pull and try again."
    fi
  else
    echo "   The profiles folder exists but holds no *_profile.csv."
    echo "   Headless Fiji probably could not load SNT; run the script from"
    echo "   the Script Editor instead, then run this again to collect."
  fi
else
  echo "   No profiles were written."
  echo "   Run $SCRIPT from Fiji's Script Editor"
  echo "   with IMAGE_NAME = \"$IMAGE\", then run this again to collect."
fi
echo

# ---- 3. the latest comparison report -----------------------------------
echo "3. Adding the most recent comparison report"
latest=$(ls -t "$HOME/Desktop"/MMPS_python_vs_fiji_differences_*.csv 2>/dev/null | head -1)
if [ -n "$latest" ]; then
  cp "$latest" "$DEST/"
  echo "   $(basename "$latest")"
else
  echo "   (none found, which is fine)"
fi
echo

# ---- 4. one archive to send --------------------------------------------
# From here on nothing may abort: the collecting is done and the archive is
# the only thing the user actually needs. An earlier version died on an
# unset variable AFTER a three-minute Fiji run and produced no zip at all.
set +u
ZIP="$DEST.zip"
( cd "$(dirname "$DEST")" && zip -qr "$(basename "$ZIP")" "$(basename "$DEST")" ) \
  && echo "Ready to send:" && echo "   $ZIP" \
  && echo "   ($(du -h "$ZIP" | cut -f1))" \
  || echo "Ready to send (zip failed, send the folder): $DEST"
echo
echo "Contents:"
ls -1 "$DEST" | sed 's/^/   /'
[ -d "$DEST/snt_profiles" ] && echo "   snt_profiles/ ($(ls -1 "$DEST/snt_profiles" | wc -l | tr -d ' ') files)"
exit 0
