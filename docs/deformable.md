# Scene, Rope and Granular


Scene uses `prepare-data --environment scene --download --output "$FOURIER_DATA/scene"`; train with both `dataset.manifest=.../train.json` and `dataset.validation_manifest=.../validation.json`. Its episode split is 90/5/5%; evaluate on `test.json`.

The native Rope/Granular release contains **whole pushes**, not primitive velocity commands. Keep it as replay input; do not train Fourier on endpoint differences. For the matched project benchmark, install the pinned PyFlex runtime separately and set `FOURIER_PYFLEX_RUNTIME` to its directory (verified `runtime.json`, native libraries and isolated `.venv`). Then:

```bash
TASK=rope  # Or granular
fourier-wm prepare-data --environment "$TASK" --download --output "$FOURIER_DATA/deformable"
fourier-wm prepare-data --environment "${TASK}_dense" --collect \
  --source "$FOURIER_DATA/deformable" --output "$FOURIER_DATA/dense"
fourier-wm train --environment "${TASK}_dense" model_family=fourier seed=42 \
  run_name="${TASK}_dense_fourier_s42" \
  dataset.manifest="$FOURIER_DATA/dense/${TASK}_dense/train.json" \
  dataset.validation_manifest="$FOURIER_DATA/dense/${TASK}_dense/validation.json"
```

Repeat with `model_family=lewm|dinowm` and seeds 42–44. All three models use the same RGB frames and 900/100 disjoint source-parent split. Each source push contributes one seeded 101-frame window where commands satisfy the declared bounds. Baselines encode native commanded displacements; Fourier converts them to rates **before** normalization/blocking and supervises three teacher-forced five-step endpoints with MSE + 0.09 SIGReg. Dense files omit full particle/robot states. Small tool-pose/target columns remain for command audits and are excluded from model inputs. Preserve the original native source for replay; arbitrary simulator resets need a separately validated replay or task-state cache.

`--resume-data` preserves committed source parents; `--parent-budget 100` completes a bounded preparation job without publishing partial data as ready. `--episodes 1` makes a limited local check, rejected by full training. Replay records source/runtime checksums, causal target commands, rejected windows and physical timing; it never estimates commands from future observed motion.

These are new primitive-step benchmarks, **not published DINO-WM success rates**. Native CPU import, GPU physics/rendering, complete exports and bounded learning/recovery must pass before full training. Primitive closed-loop PyFlex execution is not validated yet: evaluation fails explicitly until its simulator bridge and task metrics are implemented. Native endpoint baselines/evaluation remain available separately as `rope` and `granular`; their variable-duration pushes and thresholds do not transfer to the dense benchmark.
