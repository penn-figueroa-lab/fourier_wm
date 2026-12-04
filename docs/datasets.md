# Dataset contracts

The campaign command accepts `train.json`, `validation.json`, `test.json` either at a prepared dataset root or in its `manifests/` subdirectory. Manifests pin data and original-release digests, whole-episode identities, primitive command timing, camera conventions and simulator version. Keep original releases and VDS dependencies with their recorded relative paths. Hash caching is process-local and keyed by inode, size, mtime and ctime, so repeated configuration checks do not reread unchanged releases while edits still invalidate verification.

Current manipulation preparations use 3,000 MimicGen Square demonstrations (D0/D1/D2 kept identifiable: 2,700 train, 150 validation, 150 test) and the verified RoboMimic Can MH release (270/15/15). The larger Can MG release requires independent replay acceptance and must not silently replace MH. Dataset volume and distribution remain explicit limitations; matching a training recipe does not create equal data coverage.

For multimodal imports, request `environment.observation_keys=[pixels,wrist_pixels,proprio]` and the recorded wrist camera. Released RGB/robot measurements are copied when present. Missing RoboMimic observations are rendered from recorded simulator states in an isolated, version-matched native runtime. Physics is not stepped to fabricate observations. The final command without a next recorded observation is excluded from supervised transitions.

Use `fourier-wm prepare-data --environment can_mh --download --output /data/can` for the pinned MH source with its declared full observation profile. `scripts/install-robotics.sh` documents isolated runtime setup; v1.5 Can needs its separately pinned robosuite1.5.1/MuJoCo3.2.3 interpreter through `FOURIER_ROBOSUITE151_PYTHON`. MimicGen uses robosuite1.4.1/MuJoCo2.3.2 through `FOURIER_MIMICGEN_PYTHON`. Do not reuse the incompatible generic simulator.

The campaign creates a separately identified continuous-gripper manifest view when input source commands are canonical -1/0/+1. It preserves source images, commands and physics; intermediate planning magnitudes use a declared continuous target-rate execution interface. This is a project interface, not achieved finger velocity or a relabeled sign controller. Old sign-interface weights remain distinct.

Core data recipes and pinned URLs live in `src/fourier/configs/env/`. Never commit data, weights or private storage paths to source control.

## Native runtime installation

Use a fresh external directory, separate from the training environment:

```bash
export FOURIER_ROBOTICS_ROOT=/absolute/path/to/native-runtimes
bash scripts/install-robotics.sh mimicgen
bash scripts/install-robotics.sh robosuite151
source "$FOURIER_ROBOTICS_ROOT/mimicgen.env"
source "$FOURIER_ROBOTICS_ROOT/robosuite151.env"
```

The profiles pin the dependency versions used by the verified native replay checks. MimicGen additionally pins its clean upstream source commit. They do not install an operating-system OpenGL library; CPU rendering needs system libOSMesa. The default `robosuite141` profile preserves the earlier generic adapter and is separate from the MimicGen and Can profiles.
