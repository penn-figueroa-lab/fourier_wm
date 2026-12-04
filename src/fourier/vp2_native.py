"""Optional original VP2 simulator adapter; publisher reset/RGB conventions preserved.

Set FOURIER_VP2_PYTHON, FOURIER_VP2_ROBOSUITE_ROOT and FOURIER_VP2_IGIBSON_ROOT
to an isolated installation of the pinned publisher forks. The main process
keeps the model and planner in its own PyTorch environment.
"""

from pathlib import Path
import os, sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourier.process_io import _read, _send


def environment_kwargs(metadata, renderer_config):
    """Match the publisher's EnvUtils and EnvRobosuite RGB processing setup."""
    kwargs = dict(metadata["env_kwargs"])
    kwargs.pop("env_name", None)
    if (
        kwargs["control_freq"] != 1.0
        or kwargs["controller_configs"]["type"] != "OSC_POSITION"
    ):
        raise ValueError(
            "Use VP2 evaluation metadata, not seven-action goal collection metadata"
        )
    rendering = dict(renderer_config)
    rendering.update(
        render_mode="headless",
        width=256,
        height=256,
        camera_obs=True,
        msaa=True,
        enable_pbr=True,
        enable_shadow=True,
        light_dimming_factor=1.0,
        device_idx=0,
        vision_modalities=["rgb", "normal"],
    )
    kwargs.update(
        renderer="igibson",
        renderer_config=rendering,
        camera_names=["agentview_shift_2"],
        camera_depths=[False],
        camera_segmentations=[0],
        camera_heights=256,
        camera_widths=256,
        reward_shaping=False,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_object_obs=True,
        use_camera_obs=False,
        ignore_done=True,
        hard_reset=True,
        render_gpu_device_id=0,
    )
    return kwargs


class Native:
    def __init__(self):
        import subprocess, tempfile

        self.log = tempfile.TemporaryFile(mode="w+b")
        self.p = subprocess.Popen(
            [os.environ["FOURIER_VP2_PYTHON"], str(Path(__file__).resolve())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        )
        self.receive()

    def receive(self):
        import select

        if not select.select([self.p.stdout], [], [], 180)[0]:
            raise TimeoutError("Published-goal native worker")
        try:
            response = _read(self.p.stdout)
        except EOFError:
            self.log.seek(0)
            raise RuntimeError(self.log.read().decode(errors="replace")[-4000:])
        if "error" in response:
            raise RuntimeError(response["error"])
        return response["result"]

    def call(self, command, **kwargs):
        _send(self.p.stdin, dict(command=command, **kwargs))
        return self.receive()

    def close(self):
        if self.p.poll() is None:
            try:
                self.call("close")
                self.p.wait(timeout=10)
            except BaseException:
                self.p.kill()
                self.p.wait()
        for stream in [self.p.stdin, self.p.stdout, self.log]:
            stream.close()


def worker():
    import contextlib, traceback

    sys.path[:0] = [
        os.environ["FOURIER_VP2_ROBOSUITE_ROOT"],
        os.environ["FOURIER_VP2_IGIBSON_ROOT"],
    ]
    env = None
    _send(sys.stdout.buffer, dict(result=dict(ready=True)))
    try:
        while True:
            request = _read(sys.stdin.buffer)
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    import numpy as np, robosuite
                    from robosuite.utils.mjcf_utils import postprocess_model_xml

                    command = request["command"]
                    if command == "restore":
                        if env:
                            env.close()
                        from robosuite.renderers import load_renderer_config

                        metadata = request["metadata"]
                        kwargs = environment_kwargs(
                            metadata, load_renderer_config("igibson")
                        )
                        np.random.seed(42)
                        env = robosuite.make(metadata["env_name"], **kwargs)
                        env.reset()
                        env.reset_from_xml_string(postprocess_model_xml(request["xml"]))
                        env.sim.reset()
                        env.sim.set_state_from_flattened(request["state"])
                        env.sim.forward()
                        # Exact reset operation from the pinned publisher wrapper.
                        env.robots[0].controller.update_initial_joints(
                            env.robots[0]._joint_positions
                        )
                        assert env.action_dim == 4
                        error = float(
                            np.max(
                                np.abs(env.sim.get_state().flatten() - request["state"])
                            )
                        )
                        assert error < 1e-7, error
                        result = dict(
                            reset_max_state_error=error,
                            state=env.sim.get_state().flatten().copy(),
                            command_calibration=dict(
                                control_dt=float(env.control_timestep),
                                physics_dt=float(env.model_timestep),
                            ),
                            object_joint_order=[obj.joints[0] for obj in env.objects],
                            object_qpos_addresses=[
                                env.sim.model.get_joint_qpos_addr(obj.joints[0])[0]
                                for obj in env.objects
                            ],
                        )
                    elif command == "image":
                        env.viewer.update()
                        rgb = env._get_observations(force_update=True)[
                            "agentview_shift_2_image"
                        ]
                        if rgb.dtype.kind == "f":
                            rgb = (rgb * 255).clip(0, 255).astype(np.uint8)
                        result = rgb[::-1].copy()
                    elif command == 'proprio':
                        measured=env._get_observations(force_update=True)
                        result=np.concatenate([np.asarray(measured['robot0_eef_pos']),np.asarray(measured['robot0_eef_quat'])]).copy()
                        if result.shape!=(7,) or not np.isfinite(result).all():
                            raise ValueError('VP2 measured end-effector pose must have seven finite channels')
                    elif command == "step":
                        u = np.asarray(request["action"], dtype=float)
                        if (
                            u.shape != (4,)
                            or not np.isfinite(u).all()
                            or (abs(u) > 1 + 1e-6).any()
                            or abs(u[3]) > 1e-7
                        ):
                            raise ValueError(
                                "VP2 requires3bounded arm commands and fixed-zero gripper"
                            )
                        env.step(u)
                        result = dict(state=env.sim.get_state().flatten().copy())
                    elif command == "close":
                        _send(sys.stdout.buffer, dict(result=None))
                        break
                    else:
                        raise ValueError("Unknown publisher adapter command")
                _send(sys.stdout.buffer, dict(result=result))
            except BaseException:
                _send(sys.stdout.buffer, dict(error=traceback.format_exc()))
    finally:
        if env:
            env.close()


if __name__ == "__main__":
    worker()
