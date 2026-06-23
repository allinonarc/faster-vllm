#!/usr/bin/env bash
# ============================================================================
# Standalone GPU prep (same thing the compose `gpu-prep` service does).
# Run once after every host BOOT before serving. Disables xe-driver runtime-PM
# autosuspend on the 4 cards we use (2,3,4,5) so they never enter the
# suspend/resume path that deadlocks Battlemage GPUs (xe_guc_submit_reset_wait).
#
# Uses a privileged container so it works without host sudo (docker group).
# Edit CARDS to match GPU_CARD_IDS in .env if you change the GPU selection.
# ============================================================================
set -euo pipefail
CARDS="${1:-2 3 4 5}"
docker run --rm --privileged -v /dev/shm:/hostshm alpine:latest sh -c '
  for n in '"$CARDS"'; do
    echo on > /sys/class/drm/card$n/device/power/control
    echo "card$n: control=$(cat /sys/class/drm/card$n/device/power/control) runtime=$(cat /sys/class/drm/card$n/device/power/runtime_status)"
  done
  # Clear stale oneCCL/OFI PSM shm segments left by prior --ipc host runs;
  # accumulated segments make XCCL distributed init hang intermittently.
  n=$(ls /hostshm/psm_* 2>/dev/null | wc -l); rm -f /hostshm/psm_* 2>/dev/null || true
  echo "cleared $n stale /dev/shm/psm_* segments"
'
echo "Done. GPUs pinned active + shm cleaned; safe to start vLLM."
