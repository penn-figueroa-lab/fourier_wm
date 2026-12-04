#!/usr/bin/env bash
# Isolated native simulators; never install them into the training environment.
set -euo pipefail
: "${FOURIER_ROBOTICS_ROOT:?Set an external runtime directory}"
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
uv="${FOURIER_UV:-uv}"
profile="${1:-robosuite141}"
case "$profile" in
  robosuite141) variable=FOURIER_ROBOSUITE_PYTHON ;;
  robosuite151) variable=FOURIER_ROBOSUITE151_PYTHON ;;
  mimicgen) variable=FOURIER_MIMICGEN_PYTHON ;;
  *) echo 'Choose robosuite141, robosuite151 (Can MH v1.5), or mimicgen (Square D0/D1/D2).' >&2; exit 2 ;;
esac
runtime="$FOURIER_ROBOTICS_ROOT/$profile"
if [[ ! -x "$runtime/bin/python" ]]; then
  "$uv" venv --python 3.11 "$runtime"
fi
"$uv" pip sync --python "$runtime/bin/python" "$repo/src/fourier/assets/$profile.txt"
environment="$FOURIER_ROBOTICS_ROOT/$profile.env"
printf 'export %s=%q\nexport FOURIER_ROBOSUITE_GL=osmesa\n' "$variable" "$runtime/bin/python" > "$environment"
if [[ "$profile" == robosuite141 ]]; then cp "$environment" "$FOURIER_ROBOTICS_ROOT/runtime.env"; fi
printf 'Installed %s. Source %s. OSMesa rendering requires system libOSMesa.\n' "$profile" "$environment"
