#!/usr/bin/env bash
# setup_assets.sh BENCHMARK : scene / robot / object assets of one benchmark, then a check of every asset file
# against the reference inventory (sizes; SHA-256 for text, XML, URDF and configuration files).
#   libero       assets ship with the LIBERO source
#   libero_plus  assets.zip from huggingface.co/datasets/Sylvest/LIBERO-plus, extracted into the source tree
#   robocasa50   kitchen assets via robocasa/scripts/download_kitchen_assets.py of the pinned RoboCasa source
#   robotwin     robot, object and texture assets via the RoboTwin download script (assets/_download.py)
# KAIROS_ASSET_SOURCE=/path/to/env/sources: copy missing asset files from an existing installation instead.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
B=${1:?usage: setup_assets.sh libero|libero_plus|robotwin|robocasa50}
case $B in
  libero) SOURCES=(LIBERO) ;; libero_plus) SOURCES=(LIBERO-plus) ;;
  robocasa50) SOURCES=(robocasa50) ;; robotwin) SOURCES=(RoboTwin curobo) ;;
  *) die "unknown benchmark $B" ;;
esac
source "$ENV/activate.sh"
for s in "${SOURCES[@]}"; do [[ -d $ENV/sources/$s ]] || die "missing source $s: run scripts/setup_env.sh first"; done

PY=$ENV/runtimes/python310/bin/python3.10
INVENTORY=$BENCH/simulators/asset-inventory.json.gz
ASSET_TOOL=$REPO/scripts/asset_files.py
inventory() {
  "$PY" "$ASSET_TOOL" "$1" --inventory "$INVENTORY" --root "$ENV/sources" \
    --sources "${SOURCES[@]}" "${@:2}"
}

if [[ -n ${KAIROS_ASSET_SOURCE:-} ]]; then
  log "copying missing $B assets from $KAIROS_ASSET_SOURCE"
  inventory copy --from-root "$KAIROS_ASSET_SOURCE"
else
  case $B in
    libero) ;;
    libero_plus)
      ZIP=$ENV/cache/libero-plus-assets.zip
      if [[ ! -s $ZIP ]]; then
        log "downloading LIBERO-Plus assets (~9 GB)"
        hf_get Sylvest/LIBERO-plus assets.zip "$ENV/cache/libero-plus-hf" --repo-type dataset
        mv "$ENV/cache/libero-plus-hf/assets.zip" "$ZIP"
      fi
      KAIROS_BENCHMARK_ENV_ROOT=$ENV "$ENV/prefixes/libero/bin/python" "$BENCH/simulators/configure_libero_plus.py" ;;
    robocasa50)
      log "downloading RoboCasa kitchen assets (~21 GB)"
      "$ENV/prefixes/robocasa50/bin/python" "$REPO/scripts/download_robocasa_assets.py" \
        "$ENV/sources/robocasa50" "$ENV/cache/robocasa50-assets" ;;
    robotwin)
      log "downloading RoboTwin assets (~17 GB)"
      # Use the model Hub API: the frozen simulator venv does not contain huggingface_hub.
      # The pinned upstream _download.py also uses resume_download, removed in Hub 1.x.
      "$ENV/prefixes/kairos/bin/python" "$REPO/scripts/download_robotwin_assets.py" \
        "$ENV/sources/RoboTwin/assets" "$ENV/cache/robotwin-assets" ;;
  esac
fi
if [[ $B == robotwin ]]; then
  "$PY" "$ASSET_TOOL" configure-robotwin --inventory "$INVENTORY" --root "$ENV/sources" --sources RoboTwin
fi
inventory verify --report "$ENV/cache/$B-asset-verification.json"
if [[ $B == robocasa50 ]]; then   # robosuite OSC_POSE controller of the RoboCasa50 protocol (read by the runner)
  mkdir -p "$ENV/config/robocasa50"
  "$ENV/runtimes/python310/bin/python3.10" -c 'import json, sys; json.dump(dict(type="OSC_POSE", input_max=1, input_min=-1,
    output_max=[0.05, 0.05, 0.05, 0.5, 0.5, 0.5], output_min=[-0.05, -0.05, -0.05, -0.5, -0.5, -0.5], kp=150,
    damping_ratio=1, impedance_mode="fixed", kp_limits=[0, 300], damping_ratio_limits=[0, 10], position_limits=None,
    orientation_limits=None, uncouple_pos_ori=True, control_delta=True, interpolation=None, ramp_ratio=0.2),
    open(sys.argv[1], "w"), indent=2)' "$ENV/config/robocasa50/controller.json"
fi
log "$B assets ready"
