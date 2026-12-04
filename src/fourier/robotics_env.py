"""Native RoboMimic and LIBERO tasks in separate pinned simulator processes.

The main SWM/Torch environment never imports legacy simulator dependencies.
State/XML are reset-only information; policies receive configured images only.
"""

import os
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fourier.process_io import _read, _send


def reset_controller_reference(env):
    """Cold-start OSC at the recorded reset pose, not the discarded random reset.

    Setting MuJoCo qpos/qvel does not update the controller's cached Jacobian,
    pose, or nullspace reference. These are reset-only values, never policy
    observations. This initializes a new controller at the requested pose;
    it does not claim to recover an unrecorded mid-trajectory controller state.
    """
    for robot in env.robots:
        controller = robot.controller
        controller.update(force=True)
        controller.update_initial_joints(robot._joint_positions.copy())
        controller.reset_goal()


class RoboticsProcess:
    def __init__(self, spec):
        import subprocess
        import tempfile

        runtime_key = {"libero": "FOURIER_LIBERO_PYTHON", "mimicgen": "FOURIER_MIMICGEN_PYTHON", "robomimic_v15":"FOURIER_ROBOSUITE151_PYTHON"}.get(
            spec["kwargs"]["source_kind"], "FOURIER_ROBOSUITE_PYTHON")
        python = os.environ.get(runtime_key)
        if not python or not Path(python).is_file():
            raise RuntimeError(
                f"Set {runtime_key} to the isolated accepted simulator runtime"
            )
        self.log = tempfile.TemporaryFile(mode="w+b")
        self.process = subprocess.Popen(
            [python, str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            # Some upstream model-loading modules set MUJOCO_GL=egl globally.
            # The isolated renderer must keep its own explicit backend.
            env={
                **os.environ,
                "MUJOCO_GL": os.environ.get("FOURIER_ROBOSUITE_GL", "osmesa"),
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            },
        )
        try:
            self._receive()
            self.call("configure", spec=spec)
        except BaseException:
            self.close()
            raise

    def _receive(self):
        import select

        if not select.select([self.process.stdout], [], [], 180)[0]:
            raise TimeoutError("Isolated robosuite worker did not respond within 180 seconds")
        try:
            response = _read(self.process.stdout)
        except EOFError as error:
            self.log.seek(0)
            raise RuntimeError(self.log.read().decode(errors="replace")[-4000:]) from error
        if "error" in response:
            raise RuntimeError("Robosuite worker: " + response["error"])
        return response["result"]

    def call(self, command, **kwargs):
        _send(self.process.stdin, {"command": command, **kwargs})
        return self._receive()

    def close(self):
        if self.process.poll() is None:
            try:
                self.call("close")
                self.process.wait(timeout=5)
            except BaseException:
                self.process.kill()
                self.process.wait()
        for stream in (self.process.stdin, self.process.stdout, self.log):
            stream.close()


def make_env(spec, budget):
    import gymnasium as gym
    import numpy as np

    if spec["kwargs"]["source_kind"] not in {"robomimic", "robomimic_mg", "robomimic_v15", "mimicgen", "libero"}:
        raise NotImplementedError(
            "Native VP2 and RoboCasa evaluation require their own accepted runtimes; generic robosuite is not compatible"
        )

    class NativeRobotics(gym.Env):
        metadata = {"render_modes": ["rgb_array"], "render_fps": 20}
        render_mode = "rgb_array"

        def __init__(self):
            self.worker = RoboticsProcess(spec)
            self.action_space = gym.spaces.Box(-1, 1, shape=(7,), dtype=np.float32)
            self.observation_space = gym.spaces.Box(
                0, 255, shape=(spec["image_size"],) * 2 + (3,), dtype=np.uint8
            )
            self.report = None
            self.steps = 0

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.steps = 0
            return np.zeros(self.observation_space.shape, np.uint8), {}

        def set_task(self, row):
            import json

            def text(key):
                value = row[key]
                if isinstance(value, bytes):
                    value = value.decode()
                return str(value)

            self.report = self.worker.call(
                "restore",
                metadata=json.loads(text("env_args")),
                model_xml=text("model_xml"),
                state=row["state"],
            )

        def render(self):
            return self.worker.call("render")

        def policy_observations(self):
            if spec.get('observation_keys')==['pixels']:
                return {}
            if spec.get('observation_keys') not in (['pixels','wrist_pixels','proprio'],['pixels','proprio']):
                raise ValueError('Unknown robot observation profile')
            return self.worker.call('robot_observations')

        def step(self, action):
            action = np.asarray(action, dtype=np.float64)
            if (
                action.shape != (7,)
                or not np.isfinite(action).all()
                or (np.abs(action) > 1 + 1e-6).any()
            ):
                raise ValueError("Expected seven finite native OSC commands within [-1,1]")
            self.report = self.worker.call("step", action=action)
            self.steps += 1
            return (
                self.render(),
                float(self.report["success"]),
                False,
                self.steps >= budget,
                self.report,
            )

        def close(self):
            self.worker.close()

    return NativeRobotics()


def _worker():
    import contextlib
    import traceback

    env, spec, metadata_key = None, None, None
    _send(sys.stdout.buffer, {"result": {"ready": True}})
    try:
        while True:
            request = _read(sys.stdin.buffer)
            command = request["command"]
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    import json
                    import numpy as np

                    if command == "configure":
                        spec = request["spec"]
                        if spec["kwargs"]["source_kind"] not in {"robomimic", "robomimic_mg", "robomimic_v15", "mimicgen", "libero"}:
                            raise ValueError("Unsupported native robotics source")
                        result = None
                    elif command == "restore":
                        from fourier.robotics import validate_controller
                        import robosuite

                        import mujoco

                        libero = spec["kwargs"]["source_kind"] == "libero"
                        mimicgen = spec["kwargs"]["source_kind"] == "mimicgen"
                        v15 = spec['kwargs']['source_kind']=='robomimic_v15'
                        expected = ("1.4.0", "3.2.6") if libero else ("1.5.1","3.2.3") if v15 else ("1.4.1", "2.3.2") if mimicgen else ("1.4.1", "2.3.7")
                        if (robosuite.__version__, mujoco.__version__) != expected:
                            raise ValueError(f"Native runtime requires robosuite/mujoco versions {expected}")
                        metadata = request["metadata"]
                        validate_controller(metadata, spec)
                        key = json.dumps(metadata, sort_keys=True)
                        if env is None or key != metadata_key:
                            if env is not None:
                                env.close()
                            if libero:
                                env = _make_libero(metadata, spec)
                            else:
                                if mimicgen:
                                    import mimicgen  # Register Square_D0/D1/D2 in the pinned runtime.
                                kwargs = dict(metadata["env_kwargs"])
                                kwargs.update(
                                    has_renderer=False,
                                    has_offscreen_renderer=True,
                                    use_camera_obs=False,
                                )
                                env = robosuite.make(metadata["env_name"], **kwargs)
                            metadata_key = key
                        env.reset()
                        xml = _libero_xml(request["model_xml"]) if libero else env.edit_model_xml(request["model_xml"])
                        env.reset_from_xml_string(xml)
                        env.sim.reset()
                        env.sim.set_state_from_flattened(request["state"])
                        env.sim.forward()
                        # The v1.5 BASIC composite follows the native reset
                        # recipe validated by the MH replay. The v1.4.1 cache
                        # repair changes its recorded first action response.
                        from fourier.gripper_control import install_continuous_gripper
                        install_continuous_gripper(env,spec.get('gripper_interface'))
                        if not v15:reset_controller_reference(env)
                        if libero:
                            # Match LIBERO's regenerate_obs_from_state, including
                            # object/site observables after a recorded-state reset.
                            env._post_process()
                            env._update_observables(force=True)
                        error = float(
                            np.max(np.abs(env.sim.get_state().flatten() - request["state"]))
                        )
                        if error > 1e-7:
                            raise ValueError(f"Recorded reset mismatch: {error}")

                        def address(method, name):
                            value = method(name)
                            return int(value) if np.isscalar(value) else tuple(map(int, value))

                        gripper = env.robots[0].gripper
                        gripper_indexes = env.robots[0]._ref_joint_gripper_actuator_indexes
                        if v15:
                            gripper = gripper['right']
                            gripper_indexes = gripper_indexes['right']

                        result = {
                            "state": env.sim.get_state().flatten().copy(),
                            "reset_max_state_error": error,
                            "command_calibration": {
                                "physics_dt": float(env.model_timestep),
                                "control_dt": float(env.control_timestep),
                                "gripper_speed_per_tick": float(gripper.speed),
                                "gripper_ctrlrange": env.sim.model.actuator_ctrlrange[gripper_indexes].copy(),
                            },
                            "state_layout": {
                                "nq": int(env.sim.model.nq),
                                "nv": int(env.sim.model.nv),
                            },
                            "joint_names": list(env.sim.model.joint_names),
                            "joint_qpos_addresses": [
                                address(env.sim.model.get_joint_qpos_addr, n)
                                for n in env.sim.model.joint_names
                            ],
                            "joint_qvel_addresses": [
                                address(env.sim.model.get_joint_qvel_addr, n)
                                for n in env.sim.model.joint_names
                            ],
                            "native_metadata": metadata,
                            "success": bool(env._check_success()),
                        }
                    elif command == "render":
                        if "state" in request:
                            env.sim.set_state_from_flattened(request["state"])
                            env.sim.forward()
                        pixels = env.sim.render(
                            height=spec["image_size"],
                            width=spec["image_size"],
                            camera_name="agentview",
                        )
                        result = (pixels if spec["kwargs"]["source_kind"] == "libero" else pixels[::-1]).copy()
                    elif command in {'robot_observations','recorded_observations'}:
                        if command=='recorded_observations':
                            env.sim.set_state_from_flattened(request['state'])
                            env.sim.forward()
                        if spec.get('observation_keys') not in (['pixels','wrist_pixels','proprio'],['pixels','proprio']):
                            raise ValueError('Robot observations were not declared by this environment')
                        obs=env._get_observations(force_update=True)
                        robot=np.concatenate([obs[k] for k in ('robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos')]).astype(np.float32)
                        if robot.shape!=(9,) or not np.isfinite(robot).all():raise ValueError('Invalid measured robot pose')
                        result=dict(proprio=robot)
                        if 'wrist_pixels' in spec.get('observation_keys',[]):
                            wrist=env.sim.render(height=spec['image_size'],width=spec['image_size'],camera_name='robot0_eye_in_hand')
                            if spec['kwargs']['source_kind']!='libero':wrist=wrist[::-1]
                            result['wrist_pixels']=wrist.copy()
                    elif command == "step":
                        env.step(request["action"])
                        result = {
                            "state": env.sim.get_state().flatten().copy(),
                            "success": bool(env._check_success()),
                        }
                        if spec.get('gripper_interface'):
                            gripper=env.robots[0].gripper
                            if isinstance(gripper,dict):gripper=gripper['right']
                            result['commanded_gripper_target']=gripper.current_action.copy()
                            result['gripper_interface']=spec['gripper_interface']
                    elif command == "close":
                        _send(sys.stdout.buffer, {"result": None})
                        break
                    else:
                        raise ValueError("Unknown robotics worker command")
                _send(sys.stdout.buffer, {"result": result})
            except Exception:
                _send(sys.stdout.buffer, {"error": traceback.format_exc()})
    finally:
        if env is not None:
            env.close()


def _make_libero(metadata, spec):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    import numpy as np
    import robosuite

    task = spec["kwargs"]
    relative = Path(task["suite"]) / (task["task"] + ".bddl")
    recorded = Path(metadata["bddl_file"])
    if recorded.parts[-2:] != relative.parts or ".." in relative.parts:
        raise ValueError("LIBERO reset task differs from the configured BDDL task")
    # The wrapper constructs its controller from the installed defaults. Check
    # every released setting rather than silently changing those settings.
    controller = robosuite.load_controller_config(default_controller="OSC_POSE")
    for key, value in metadata["env_kwargs"]["controller_configs"].items():
        actual = controller.get(key)
        if isinstance(value, (int, float, list)):
            if actual is None or not np.allclose(actual, value):
                raise ValueError("LIBERO controller default differs: " + key)
        elif actual != value:
            raise ValueError("LIBERO controller default differs: " + key)
    kwargs = dict(metadata["env_kwargs"])
    kwargs.pop("controller_configs")
    kwargs.update(bddl_file_name=str(Path(get_libero_path("bddl_files")) / relative),
                  camera_heights=spec["image_size"], camera_widths=spec["image_size"],
                  has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False)
    return OffScreenRenderEnv(**kwargs).env


def _libero_xml(xml):
    import xml.etree.ElementTree as ET
    from libero.libero import get_libero_path
    import robosuite

    tree = ET.fromstring(xml)
    for element in tree.findall(".//asset/*"):
        name = element.get("file", "")
        if "/robosuite/" in name:
            element.set("file", str(Path(robosuite.__file__).parent / name.rsplit("/robosuite/", 1)[1]))
        elif "/assets/" in name:
            element.set("file", str(Path(get_libero_path("assets")) / name.split("/assets/", 1)[1]))
    return ET.tostring(tree, encoding="unicode")


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    _worker()
