"""Reset, finite-state and native-time checks; independent of source replay drift."""
import math
import numpy as np


class NativeCommandAudit:
    def __init__(self, control_dt):
        if not math.isfinite(control_dt) or control_dt<=0:
            raise ValueError('Positive finite native command period required')
        self.control_dt=control_dt
        self.resets=0
        self.commands=0
        self.max_reset_error=0.
        self.max_time_error=0.
        self.reset_images=0
        self.max_reset_pixel_mae=0.

    def state(self, report):
        state=np.asarray(report['state'],dtype=float)
        if state.ndim!=1 or state.size<2 or not np.isfinite(state).all():
            raise ValueError('Native simulator state must be finite and flattened')
        return state

    def reset(self, report, requested_state):
        state=self.state(report)
        requested=np.asarray(requested_state,dtype=float)
        if requested.shape!=state.shape or not np.isfinite(requested).all():
            raise ValueError('Recorded reset state schema differs')
        error=float(np.max(np.abs(state-requested)))
        if error>1e-7:raise ValueError('Native reset differs from requested state')
        calibration=report['command_calibration']
        dt=float(calibration['control_dt']);physics=float(calibration['physics_dt'])
        if (not math.isfinite(dt) or not math.isfinite(physics) or physics<=0
            or abs(dt-self.control_dt)>1e-8
            or abs(dt/physics-round(dt/physics))>1e-7):
            raise ValueError('Native controller/physics periods disagree with the frozen contract')
        self.resets+=1;self.max_reset_error=max(self.max_reset_error,error)

    def step(self, before, after):
        a,b=self.state(before),self.state(after)
        if a.shape!=b.shape:raise ValueError('Native state schema changed during a command')
        error=abs(float(b[0]-a[0])-self.control_dt)
        if error>1e-6:raise ValueError('Native command advanced the wrong amount of simulation time')
        self.commands+=1;self.max_time_error=max(self.max_time_error,error)

    def reset_image(self, actual, recorded):
        a,b=np.asarray(actual),np.asarray(recorded)
        if (a.shape!=b.shape or a.ndim!=3 or a.shape[-1]!=3
            or a.dtype!=np.uint8 or b.dtype!=np.uint8 or float(b.std())<1.):
            raise ValueError('Expected aligned nonempty source/native uint8 RGB')
        error=float(np.abs(a.astype(float)-b.astype(float)).mean())
        if error>5.:raise ValueError('Reset RGB disagrees with the frozen source camera convention')
        self.reset_images+=1;self.max_reset_pixel_mae=max(self.max_reset_pixel_mae,error)

    def evidence(self):
        return dict(resets=self.resets,commands=self.commands,control_dt_seconds=self.control_dt,
            max_reset_state_error=self.max_reset_error,max_command_time_error_seconds=self.max_time_error,
            calibrated_reset_images=self.reset_images,max_reset_pixel_mae=self.max_reset_pixel_mae,
            source_expert_endpoint_matching_required=False)


def replay_is_finite(report):
    """A finite drift can be dynamics sensitivity; a NaN is never admissible."""
    return bool(report['records']) and all(
        math.isfinite(row[phase][key]) and row[phase][key]>=0
        for row in report['records'] for phase in ('prefix','endpoint')
        for key in ('object_position_error_m','eef_position_error_m'))
