"""Standalone reward-independent MuJoCo adapter for the v2 task contract."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from so_arm101_v2.contracts import (
    JOINT_NAMES,
    PickPlaceMeasurement,
    TaskMeasurement,
    act_to_mujoco_qpos,
    bench_hold_decision,
    evaluate_physical_command,
    mujoco_qpos_to_act,
    physical_normalized_to_act,
)
from so_arm101_v2.data import preprocess_wrist_image

from .appearance import ModelAppearanceSnapshot, apply_appearance, resolve_scene_ids
from .contact import check_block_face_gripped
from .suites import SimulationScenario


def _mujoco() -> Any:
    try:
        import mujoco
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("simulation requires the 'sim' extra") from exc
    return mujoco


@dataclass(frozen=True)
class CommandApplication:
    requested_act: np.ndarray
    executed_act: np.ndarray
    command_bound_violation: bool
    delta_limiter_activated: bool
    nonfinite_command: bool
    act_clip_mask: np.ndarray
    mujoco_clip_mask: np.ndarray
    relative_limit_mask: np.ndarray


@dataclass(frozen=True)
class PrivilegedStateSnapshot:
    """Finite pre-action simulator state used only by diagnostic policies."""

    current_act: np.ndarray
    robot_qvel: np.ndarray
    cube_position: np.ndarray
    cube_quaternion_wxyz: np.ndarray
    cube_linear_velocity: np.ndarray
    cube_angular_velocity: np.ndarray


@dataclass(frozen=True)
class PrivilegedContactSnapshot:
    """Causal pre-action contact state exposed only to diagnostic policies."""

    any_contact: bool
    bilateral_interior_contact: bool
    strict_bilateral_grasp: bool

    def as_array(self) -> np.ndarray:
        return np.asarray(
            (
                self.any_contact,
                self.bilateral_interior_contact,
                self.strict_bilateral_grasp,
            ),
            dtype=np.float32,
        )


_PHYSICS_ARRAYS = ("actuator_gainprm", "actuator_biasprm", "dof_frictionloss", "body_mass", "body_inertia", "geom_friction")


class MujocoTaskAdapter:
    """Own one MuJoCo model/data pair without importing the legacy environment."""

    def __init__(self, model_path: str | Path, *, image_size: int = 256) -> None:
        if image_size != 256:
            raise ValueError("v2 wrist observations are fixed at 256x256")
        mujoco = _mujoco()
        self.model_path = Path(model_path).resolve()
        from so_arm101_v2.contracts.bench import scene_bench_config
        from so_arm101_v2.contracts.joint_map import LEGACY_JOINT_MAP
        self.bench = scene_bench_config(self.model_path)
        self.joint_map = self.bench.joint_map_object if self.bench is not None else LEGACY_JOINT_MAP
        if not self.model_path.is_file():
            raise FileNotFoundError(f"MuJoCo model does not exist: {self.model_path}")
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self._renderer: Any | None = None
        self._lens_renderer: Any | None = None
        # Stress evaluations only (simulation/lag_stress.py): per-joint first-order response in front of the
        # actuators, so the simulated servos lag like the measured real ones. None = the certified scene, untouched.
        self.command_response: np.ndarray | None = None
        self.lens = self.bench.lens_model if self.bench is not None else None
        if self.lens is not None:
            # The lens render needs an offscreen buffer at least as large as itself.
            rw, rh = self.lens.render_size
            self.model.vis.global_.offwidth = max(int(self.model.vis.global_.offwidth), rw)
            self.model.vis.global_.offheight = max(int(self.model.vis.global_.offheight), rh)
        from .arm_profiles import arm_profile
        self.arm_profile = arm_profile(self.model)   # SO-100 or SO-101 gripper geometry (simulation/arm_profiles.py)
        self._joint_qpos = []
        self._joint_dof = []
        self._actuator_ids = []
        for name in JOINT_NAMES:
            joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            actuator = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if joint < 0 or actuator < 0:
                raise ValueError(f"MuJoCo model is missing named joint/actuator {name!r}")
            self._joint_qpos.append(int(self.model.jnt_qposadr[joint]))
            self._joint_dof.append(int(self.model.jnt_dofadr[joint]))
            self._actuator_ids.append(actuator)
        block_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "red_block")
        if block_body < 0:
            raise ValueError("MuJoCo model is missing red_block")
        block_joint = int(self.model.body_jntadr[block_body])
        self._block_qpos = int(self.model.jnt_qposadr[block_joint])
        self._block_dof = int(self.model.jnt_dofadr[block_joint])
        self._block_body = block_body
        self._fixed_body = int(self.model.body("gripper").id)
        self._moving_body = int(self.model.body("moving_jaw_so101_v1").id)
        self.initial_cube_height = 0.0
        self.control_origin_time = 0.0
        self.control_actions = 0
        self._previous_privileged_snapshot: PrivilegedStateSnapshot | None = None
        self._previous_contact_snapshot: PrivilegedContactSnapshot | None = None
        # Appearance randomization (contracts/appearance.py + simulation/appearance.py): the pristine
        # snapshot is captured once; a scenario with an appearance_seed writes a draw into the model
        # at reset, a scenario without one restores the snapshot. Renderers are recreated on transitions
        # because texture binding is baked into a render context.
        self._appearance_ids = resolve_scene_ids(self.model) if self.bench is not None else None
        self._appearance_pristine = ModelAppearanceSnapshot.capture(self.model) if self.bench is not None else None
        self._appearance_applied = False
        self.appearance_seed: int | None = None
        self.appearance_params = None
        self._skybox_visible = True
        # Placement randomization: the square (napkin geom, a static world geom) and the visual towel body
        # are moved/yawed at every reset from the scenario or the config's nominal square (geom_pos is not
        # part of the appearance snapshot, so it is written explicitly each time).
        self._napkin_geom = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "napkin")) if self.bench is not None else -1
        self._towel_body = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "towel_visual")) if self.bench is not None else -1
        self._nominal_napkin_pos = self.model.geom_pos[self._napkin_geom].copy() if self._napkin_geom >= 0 else None
        self._nominal_napkin_quat = self.model.geom_quat[self._napkin_geom].copy() if self._napkin_geom >= 0 else None
        self._nominal_towel_pos = self.model.body_pos[self._towel_body].copy() if self._towel_body >= 0 else None
        if self._napkin_geom >= 0:
            # The compiler marks the axis-aligned napkin as sharing the world body's rotation
            # (mjSAMEFRAME_BODYROT), which makes kinematics ignore geom_quat; clear it so a yawed square renders
            # and collides as yawed. Bit-neutral for the nominal (identity) orientation.
            self.model.geom_sameframe[self._napkin_geom] = 0
        self.square_center_xy: tuple[float, float] | None = None
        self.square_yaw_rad: float = 0.0
        # Physics randomization (contracts/physics.py, 2026-11-05): the scene's own physics arrays are snapshotted
        # once and restored at every reset; a scenario naming a regime gets its draw applied after the settle check.
        # Off (physics_params None) everything below is a no-op and the adapter behaves bit for bit as before.
        self._arm_bodies = sorted({int(self.model.jnt_bodyid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)])
                                   for name in JOINT_NAMES})
        self._cube_geoms = [g for g in range(self.model.ngeom) if int(self.model.geom_bodyid[g]) == block_body]
        self._physics_pristine = {name: getattr(self.model, name).copy() for name in _PHYSICS_ARRAYS}
        self._physics_applied = False
        self.physics_params = None
        self._ctrl_queue: list[tuple[float, np.ndarray]] = []
        self._pause_unsafe = False

    @property
    def renderer(self) -> Any:
        # Lazy so pixel-free rollouts never create an offscreen GL context.
        if self._renderer is None:
            self._renderer = _mujoco().Renderer(self.model, height=256, width=256)
        return self._renderer

    @property
    def lens_renderer(self) -> Any:
        if self._lens_renderer is None:
            rw, rh = self.lens.render_size
            self._lens_renderer = _mujoco().Renderer(self.model, height=rh, width=rw)
        return self._lens_renderer

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._lens_renderer is not None:
            self._lens_renderer.close()
            self._lens_renderer = None

    def _configure_appearance(self, scenario: SimulationScenario) -> None:
        seed = scenario.appearance_seed
        if seed is None and not self._appearance_applied:
            return  # pristine -> pristine: the fixed-appearance path never touches the model
        if seed is not None and (self.bench is None or self.bench.appearance_regime is None):
            raise ValueError(f"scenario {scenario.scenario_id!r} carries an appearance seed but the bench config has no appearance regime")
        self.close()  # texture binding and texel data are baked into render contexts
        self._appearance_pristine.restore(self.model)
        self._appearance_applied = False
        self.appearance_seed = None
        self.appearance_params = None
        self._skybox_visible = True
        if seed is None:
            return
        from so_arm101_v2.contracts.appearance import resolve_appearance
        params = resolve_appearance(self.bench.appearance_regime, seed)
        apply_appearance(self.model, params, self._appearance_ids, self._appearance_pristine)
        self._appearance_applied = True
        self.appearance_seed = int(seed)
        self.appearance_params = params
        self._skybox_visible = params.skybox != "off"

    @property
    def appearance_record(self) -> dict[str, Any] | None:
        """Evidence for the current scenario's look: None on the pristine path."""
        if self.appearance_params is None:
            return None
        from so_arm101_v2.contracts.appearance import APPEARANCE_RESOLVER_VERSION
        regime = self.bench.appearance_regime
        return dict(seed=self.appearance_seed, resolver=APPEARANCE_RESOLVER_VERSION, regime=regime.name,
                    regime_version=regime.version, params=self.appearance_params.as_record())

    def _apply_placement(self, scenario: SimulationScenario) -> None:
        """Put the square (and the visual towel under it) where the scenario says, every reset."""
        if self.bench is None:
            if scenario.square_center_xy is not None or scenario.square_yaw_rad != 0.0:
                raise ValueError("square placement requires a bench scene")
            return
        mujoco = _mujoco()
        square = scenario.square_center_xy if scenario.square_center_xy is not None else tuple(self.bench.square_center_xy)
        yaw = float(scenario.square_yaw_rad)
        if scenario.square_center_xy is not None and self.bench.placement_regime is None and tuple(square) != tuple(self.bench.square_center_xy):
            raise ValueError(f"scenario {scenario.scenario_id!r} moves the square but the bench config has no placement regime")
        self.model.geom_pos[self._napkin_geom, 0] = float(square[0])
        self.model.geom_pos[self._napkin_geom, 1] = float(square[1])
        self.model.geom_pos[self._napkin_geom, 2] = float(self._nominal_napkin_pos[2])
        yaw_quat = np.zeros(4)
        mujoco.mju_axisAngle2Quat(yaw_quat, np.array([0.0, 0.0, 1.0]), yaw)
        napkin_quat = np.zeros(4)
        mujoco.mju_mulQuat(napkin_quat, yaw_quat, self._nominal_napkin_quat)
        self.model.geom_quat[self._napkin_geom] = napkin_quat
        if self._towel_body >= 0:
            self.model.body_pos[self._towel_body, 0] = float(square[0])
            self.model.body_pos[self._towel_body, 1] = float(square[1])
            self.model.body_pos[self._towel_body, 2] = float(self._nominal_towel_pos[2])
            # Compose the placement yaw onto the appearance draw's own towel yaw (or the pristine identity), never onto
            # the current model value: the pristine->pristine appearance path leaves the model untouched between resets.
            base_quat = self._appearance_pristine.arrays["body_quat"][self._towel_body].copy()
            towel = getattr(self.appearance_params, "towel", None)
            if towel is not None:
                draw_yaw = float(towel[2])
                base_quat = np.array([np.cos(draw_yaw / 2), 0.0, 0.0, np.sin(draw_yaw / 2)], dtype=np.float64)
            towel_quat = np.zeros(4)
            mujoco.mju_mulQuat(towel_quat, yaw_quat, base_quat)
            self.model.body_quat[self._towel_body] = towel_quat
        self.square_center_xy = (float(square[0]), float(square[1]))
        self.square_yaw_rad = yaw

    @property
    def placement_record(self) -> dict[str, Any] | None:
        """Evidence for a scenario that moved the square; None on the nominal square with no yaw."""
        if self.bench is None or (self.square_center_xy == tuple(self.bench.square_center_xy) and self.square_yaw_rad == 0.0):
            return None
        from so_arm101_v2.contracts.placement import PLACEMENT_RESOLVER_VERSION
        return dict(square_center_xy=list(self.square_center_xy), square_yaw_rad=self.square_yaw_rad, resolver=PLACEMENT_RESOLVER_VERSION)

    def _set_skybox_flag(self, renderer: Any, camera: str) -> None:
        mujoco = _mujoco()
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 1 if (camera != "wrist_camera" or self._skybox_visible) else 0

    def reset(self, scenario: SimulationScenario) -> None:
        if self.bench is not None:
            self.bench.validate_qpos(scenario.robot_qpos_mujoco)
        elif scenario.appearance_seed is not None:
            raise ValueError("appearance seeds require a bench scene")
        mujoco = _mujoco()
        self._restore_physics()
        self._configure_appearance(scenario)
        self._apply_placement(scenario)    # after the appearance restore, which rewrites body_pos/body_quat
        mujoco.mj_resetData(self.model, self.data)
        for address, value, actuator in zip(
            self._joint_qpos, scenario.robot_qpos_mujoco, self._actuator_ids, strict=True
        ):
            self.data.qpos[address] = value
            self.data.ctrl[actuator] = value
        start = self._block_qpos
        self.data.qpos[start:start + 3] = scenario.cube_position_m
        self.data.qpos[start + 3:start + 7] = scenario.cube_quaternion_wxyz
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)
        robot_error = np.max(np.abs(self.mujoco_qpos() - np.asarray(scenario.robot_qpos_mujoco)))
        cube_error = np.linalg.norm(self.data.body("red_block").xpos[:2] - np.asarray(scenario.cube_position_m[:2]))
        if robot_error > 0.02 + 1e-9 or cube_error > 0.002 + 1e-9:
            raise RuntimeError(
                f"settled reset exceeds contract tolerance: robot={robot_error}, cube_xy={cube_error}"
            )
        if scenario.physics_regime is not None:
            # After the settle check (as tools/fit_servo_model.py does): a soft draw starts sagging from step 0, as
            # the real arm does when torque comes on, instead of failing the reset tolerance.
            self._apply_physics(scenario)
            if self.physics_params.joint_offset_pose:
                self._shift_start_pose()
        self.initial_cube_height = float(self.data.body("red_block").xpos[2])
        self.control_origin_time = float(self.data.time)
        self.control_actions = 0
        # A two-frame policy repeats the reset observation at action zero.  Each
        # subsequent command application replaces these with the actual
        # preceding pre-action state, including during oracle-controlled prefixes.
        self._previous_privileged_snapshot = self.privileged_state()
        self._previous_contact_snapshot = self.privileged_contact_state()

    def _shift_start_pose(self) -> None:
        """Put the arm where its READINGS equal the reset pose (true pose = reset pose minus the joint offset).

        The physical runner starts an episode by driving the readings to the recorded start pose; with wrong joint
        zeros the true pose, camera included, is then off by the offset. The cube has already settled and stays put.
        """
        mujoco = _mujoco()
        true_act = self.current_act() - self.physics_params.offset_act()
        for address, actuator, value in zip(self._joint_qpos, self._actuator_ids, self.joint_map.act_to_mujoco(true_act), strict=True):
            self.data.qpos[address] = float(value)
            self.data.ctrl[actuator] = float(value)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _restore_physics(self) -> None:
        self._ctrl_queue = []
        self._pause_unsafe = False
        self.physics_params = None
        if self._physics_applied:
            for name, values in self._physics_pristine.items():
                getattr(self.model, name)[:] = values
            self._physics_applied = False

    def _apply_physics(self, scenario: SimulationScenario) -> None:
        from so_arm101_v2.contracts.physics import physics_regime, resolve_physics
        params = resolve_physics(physics_regime(scenario.physics_regime), scenario.physics_seed)
        model, pristine = self.model, self._physics_pristine
        for i, (actuator, dof) in enumerate(zip(self._actuator_ids, self._joint_dof, strict=True)):
            model.actuator_gainprm[actuator, 0] = pristine["actuator_gainprm"][actuator, 0] * params.kp_scale[i]
            model.actuator_biasprm[actuator, 1] = pristine["actuator_biasprm"][actuator, 1] * params.kp_scale[i]
            model.actuator_biasprm[actuator, 2] = pristine["actuator_biasprm"][actuator, 2] * params.kv_scale[i]
            model.dof_frictionloss[dof] = pristine["dof_frictionloss"][dof] * params.friction_scale[i]
        for body in self._arm_bodies:
            model.body_mass[body] = pristine["body_mass"][body] * params.arm_mass_scale
            model.body_inertia[body] = pristine["body_inertia"][body] * params.arm_mass_scale
        block = self._block_body
        ratio = params.cube_mass_kg / float(pristine["body_mass"][block])
        model.body_mass[block] = params.cube_mass_kg
        model.body_inertia[block] = pristine["body_inertia"][block] * ratio
        for geom in self._cube_geoms:
            model.geom_friction[geom, 0] = params.cube_friction
        self._physics_applied = True
        self.physics_params = params

    @property
    def physics_record(self) -> dict[str, Any] | None:
        """The episode's physics draw (contracts/physics.py), or None for the scene's own physics."""
        if self.physics_params is None:
            return None
        from so_arm101_v2.contracts.physics import PHYSICS_RESOLVER_VERSION, physics_regime
        return {"resolver": PHYSICS_RESOLVER_VERSION, "regime": physics_regime(self.physics_params.regime).identity(),
                "params": self.physics_params.as_record()}

    def observed_act(self) -> np.ndarray:
        """The joint state a policy sees: the true state plus the regime's keyed sensor noise (none when off)."""
        current = self.current_act()
        if self.physics_params is None:
            return current
        return (current + self.physics_params.sensor_noise_act(self.control_actions) + self.physics_params.offset_act()).astype(np.float32)

    def joint_offset_act(self) -> np.ndarray:
        """Reported joint frame minus the true frame (contracts/physics.py joint_offset_deg); zeros when off.

        A policy reads and commands in the reported frame. ``apply_policy_command`` takes reported-frame commands and
        returns reported-frame records; a privileged controller that plans in the true frame adds this to its command.
        """
        if self.physics_params is None:
            return np.zeros(6, dtype=np.float32)
        return self.physics_params.offset_act()

    def _write_ctrl(self, qpos: Any) -> None:
        for actuator, value in zip(self._actuator_ids, qpos, strict=True):
            self.data.ctrl[actuator] = float(value)

    def _physics_step(self) -> None:
        """One substep with the command-delay queue drained first (physics randomization only)."""
        mujoco = _mujoco()
        while self._ctrl_queue and self._ctrl_queue[0][0] <= self.data.time + 1e-12:
            self._write_ctrl(self._ctrl_queue.pop(0)[1])
        mujoco.mj_step(self.model, self.data)

    def inference_pause(self, boundary: int) -> float:
        """The policy is thinking: physics runs for the drawn pause with the last command held (servos keep tracking).

        Call it right after the frame and state for chunk boundary ``boundary`` were read, as on the real arm, where
        the observation is taken, inference blocks, and the servos keep moving meanwhile. The action clock does not
        advance (the control origin shifts by the pause). An unsafe contact during the pause is reported by the next
        measurement. Returns the pause in seconds; 0 without physics randomization.
        """
        if self.physics_params is None:
            return 0.0
        seconds = self.physics_params.pause_s(boundary)
        if seconds <= 0.0:
            return 0.0
        end = self.data.time + seconds
        while self.data.time + 1e-12 < end:
            self._physics_step()
            if self._unsafe_contact(float(self.data.body("red_block").xpos[2] - self.initial_cube_height)):
                self._pause_unsafe = True
        self.control_origin_time += seconds
        return seconds

    def mujoco_qpos(self) -> np.ndarray:
        return np.asarray([self.data.qpos[address] for address in self._joint_qpos], dtype=np.float32)

    def current_act(self) -> np.ndarray:
        return self.joint_map.mujoco_to_act(self.mujoco_qpos())

    def privileged_state(self) -> PrivilegedStateSnapshot:
        quaternion = np.asarray(self.data.qpos[self._block_qpos + 3:self._block_qpos + 7], dtype=np.float32).copy()
        norm = float(np.linalg.norm(quaternion))
        if norm <= 0 or not np.isfinite(norm):
            raise RuntimeError("cube quaternion is invalid")
        quaternion /= np.float32(norm)
        if quaternion[0] < 0:
            quaternion *= np.float32(-1.0)
        snapshot = PrivilegedStateSnapshot(
            current_act=self.current_act(),
            robot_qvel=np.asarray([self.data.qvel[address] for address in self._joint_dof], dtype=np.float32),
            cube_position=np.asarray(self.data.body("red_block").xpos, dtype=np.float32).copy(),
            cube_quaternion_wxyz=quaternion,
            cube_linear_velocity=np.asarray(self.data.qvel[self._block_dof:self._block_dof + 3], dtype=np.float32).copy(),
            cube_angular_velocity=np.asarray(self.data.qvel[self._block_dof + 3:self._block_dof + 6], dtype=np.float32).copy(),
        )
        arrays = tuple(getattr(snapshot, field) for field in snapshot.__dataclass_fields__)
        if not all(np.all(np.isfinite(array)) for array in arrays):
            raise RuntimeError("privileged state contains nonfinite values")
        return snapshot

    def privileged_contact_state(self) -> PrivilegedContactSnapshot:
        """Measure contact at the current state without applying or advancing a command."""
        strict, _, diagnostics = check_block_face_gripped(self.model, self.data)
        return PrivilegedContactSnapshot(
            any_contact=self._any_cube_robot_contact(),
            bilateral_interior_contact=bool(diagnostics["bilateral_interior_face_contact"]),
            strict_bilateral_grasp=bool(strict),
        )

    def previous_privileged_state(self) -> PrivilegedStateSnapshot:
        if self._previous_privileged_snapshot is None:
            raise RuntimeError("adapter has not been reset")
        return self._previous_privileged_snapshot

    def previous_privileged_contact_state(self) -> PrivilegedContactSnapshot:
        if self._previous_contact_snapshot is None:
            raise RuntimeError("adapter has not been reset")
        return self._previous_contact_snapshot

    def rebase_observation_history(self) -> None:
        """Repeat the current state as history after diagnostic setup mutates derived state."""
        self._previous_privileged_snapshot = self.privileged_state()
        self._previous_contact_snapshot = self.privileged_contact_state()

    def render(self, camera: str = "wrist_camera") -> np.ndarray:
        self._set_skybox_flag(self.renderer, camera)
        self.renderer.update_scene(self.data, camera=camera)
        image = np.asarray(self.renderer.render(), dtype=np.uint8)
        if image.shape != (256, 256, 3):
            raise RuntimeError(f"MuJoCo rendered unexpected image shape {image.shape}")
        return image

    def render_wrist_observation(self) -> np.ndarray:
        """The 256x256 wrist observation: the lens-resampled wider render when the bench has a lens, else the pinhole."""
        if self.lens is None:
            return self.render("wrist_camera")
        self._set_skybox_flag(self.lens_renderer, "wrist_camera")
        self.lens_renderer.update_scene(self.data, camera="wrist_camera")
        render = np.asarray(self.lens_renderer.render(), dtype=np.uint8)
        rw, rh = self.lens.render_size
        if render.shape != (rh, rw, 3):
            raise RuntimeError(f"MuJoCo rendered unexpected lens image shape {render.shape}")
        image = self.lens.sim_operator().apply(render)
        if image.shape != (256, 256, 3):
            raise RuntimeError(f"lens operator produced unexpected image shape {image.shape}")
        if self.appearance_params is not None:
            # Photometric ops act on the observation (post-operator: the 8x5 supersampling would average
            # pre-operator noise away) and are keyed on the control step so repeated renders are idempotent.
            from so_arm101_v2.contracts.appearance import apply_photometric
            image = apply_photometric(image, self.appearance_params.photometric, seed=self.appearance_seed, frame_index=self.control_actions)
        return image

    def observation(
        self, *, render_pixels: bool = True
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray]:
        if not render_pixels:
            return None, None, self.observed_act()
        raw = self.render_wrist_observation()
        return raw, preprocess_wrist_image(raw), self.observed_act()

    def apply_policy_command(self, requested_act: Any) -> CommandApplication:
        # Capture before changing actuator controls.  After the physics period
        # advances, this is exactly the previous pre-action observation.
        self._previous_privileged_snapshot = self.privileged_state()
        self._previous_contact_snapshot = self.privileged_contact_state()
        current = self.current_act()
        offset = self.joint_offset_act()
        shifted = bool(offset.any())
        # joint_offset_pose: the gate works on the readings, as the physical runner's does (it has nothing else), and
        # only the actuators get the true frame. Otherwise (experiment 51) the gate works in the true frame.
        gate_on_readings = shifted and self.physics_params.joint_offset_pose
        if gate_on_readings:
            current = (current + offset).astype(np.float32)
        elif shifted:   # reported frame -> true frame; the gate and the actuators work in the true frame
            requested_act = np.asarray(requested_act, dtype=np.float32) - offset
        # The gate (nonfinite -> current; bench: any mask -> hold) is shared with
        # the physical runner so both lanes execute the identical rule.
        decision = bench_hold_decision(
            current, requested_act,
            shoulder_floor=self.bench.shoulder_floor if self.bench else None,
            joint_map=None if self.joint_map.legacy else self.joint_map,
            hold_on_any_mask=self.bench is not None,
        )
        evaluation = decision.evaluation
        qpos = self.joint_map.act_to_mujoco(decision.executed_act - offset if gate_on_readings else decision.executed_act)
        if self.command_response is not None:
            previous = np.asarray([self.data.ctrl[actuator] for actuator in self._actuator_ids], dtype=np.float64)
            qpos = previous + np.asarray(self.command_response, dtype=np.float64) * (np.asarray(qpos, dtype=np.float64) - previous)
        if self.physics_params is not None and self.physics_params.latency_s > 0.0:
            # Command latency: the servos see this command latency_s from now (applied at that substep).
            self._ctrl_queue.append((float(self.data.time) + self.physics_params.latency_s, np.array(qpos, dtype=np.float64)))
        else:
            for actuator, value in zip(self._actuator_ids, qpos, strict=True):
                self.data.ctrl[actuator] = float(value)
        return CommandApplication(
            requested_act=(decision.requested_act + offset).astype(np.float32) if shifted and not gate_on_readings else decision.requested_act,
            executed_act=(decision.executed_act + offset).astype(np.float32) if shifted and not gate_on_readings else decision.executed_act,
            command_bound_violation=decision.command_bound_violation,
            delta_limiter_activated=decision.delta_limiter_activated,
            nonfinite_command=decision.nonfinite,
            act_clip_mask=evaluation.act_clip_mask,
            mujoco_clip_mask=evaluation.mujoco_clip_mask,
            relative_limit_mask=evaluation.relative_limit_mask,
        )

    def apply_external_physical_gripper_opening(self, units: float) -> None:
        current = self.current_act()
        evaluation = evaluate_physical_command(current, current, joint_map=None if self.joint_map.legacy else self.joint_map)
        physical = evaluation.current_physical.copy()
        physical[5] = np.clip(physical[5] + units, 0.0, 100.0)
        qpos = self.joint_map.act_to_mujoco(physical_normalized_to_act(physical))
        for actuator, value in zip(self._actuator_ids, qpos, strict=True):
            self.data.ctrl[actuator] = float(value)

    def advance_control_period(self) -> int:
        mujoco = _mujoco()
        self.control_actions += 1
        target = self.control_origin_time + self.control_actions / 30.0
        steps = 0
        if self.physics_params is not None:
            while self.data.time + 1e-12 < target:
                self._physics_step()
                steps += 1
            return steps
        while self.data.time + 1e-12 < target:
            mujoco.mj_step(self.model, self.data)
            steps += 1
        return steps

    def _any_cube_robot_contact(self) -> bool:
        for contact in self.data.contact[: self.data.ncon]:
            bodies = {
                int(self.model.geom_bodyid[contact.geom1]),
                int(self.model.geom_bodyid[contact.geom2]),
            }
            if self._block_body in bodies and (self._fixed_body in bodies or self._moving_body in bodies):
                return True
        return False

    def _unsafe_contact(self, height_gain: float) -> bool:
        if height_gain <= 0.002:
            return False
        allowed = {self._block_body, self._fixed_body, self._moving_body}
        for contact in self.data.contact[: self.data.ncon]:
            bodies = {
                int(self.model.geom_bodyid[contact.geom1]),
                int(self.model.geom_bodyid[contact.geom2]),
            }
            if self._block_body in bodies and any(body not in allowed for body in bodies):
                return True
        return False

    def _consume_pause_unsafe(self) -> bool:
        flagged, self._pause_unsafe = self._pause_unsafe, False
        return flagged

    def measurement(self, command: CommandApplication | None = None) -> tuple[TaskMeasurement, dict[str, Any]]:
        cube = self.data.body("red_block").xpos.copy()
        fixed = self.data.site("fixed_jaw_tip").xpos.copy()
        moving = self.data.site("moving_jaw_tip").xpos.copy()
        jaw_center = 0.5 * (fixed + moving)
        height_gain = float(cube[2] - self.initial_cube_height)
        strict, force, diagnostics = check_block_face_gripped(self.model, self.data)
        command = command or CommandApplication(
            requested_act=self.current_act(), executed_act=self.current_act(),
            command_bound_violation=False, delta_limiter_activated=False,
            nonfinite_command=False, act_clip_mask=np.zeros(6, bool),
            mujoco_clip_mask=np.zeros(6, bool), relative_limit_mask=np.zeros(6, bool),
        )
        measurement = TaskMeasurement(
            jaw_cube_distance_m=float(np.linalg.norm(jaw_center - cube)),
            any_contact=self._any_cube_robot_contact(),
            bilateral_interior_contact=bool(diagnostics["bilateral_interior_face_contact"]),
            strict_bilateral_grasp=bool(strict), cube_height_gain_m=height_gain,
            unsafe_contact=self._unsafe_contact(height_gain) or self._consume_pause_unsafe(),
            command_bound_violation=command.command_bound_violation or bool(
                self.bench is not None and self._floor_check_qpos()[1] < self.bench.mujoco_low[1]),
            delta_limiter_activated=command.delta_limiter_activated,
            nonfinite_command=command.nonfinite_command,
        )
        return measurement, {"grip_force_n": float(force), **diagnostics}

    def _floor_check_qpos(self) -> np.ndarray:
        """The joint pose the shoulder-floor check scores: the true pose, except under ``joint_offset_pose``, where it
        is the pose the READINGS say (true + offset, no sensor noise), the frame ``apply_policy_command`` gates in.

        Until 2026-11-29 the check was always on the true pose. The reset pose sits about one unit above the floor, so
        a zero-shift draw that tipped the true shoulder below it flagged the episode at step 1 and no pickup was ever
        counted (experiment 60: 6 of 30 draws at 3 degrees, 11 of 30 at 5), although the readings never left the
        allowed range. The physical runner can only check readings.
        """
        if self.physics_params is None or not self.physics_params.joint_offset_pose:
            return self.mujoco_qpos()
        return np.asarray(self.joint_map.act_to_mujoco(self.current_act() + self.physics_params.offset_act()), dtype=np.float32)

    def pick_place_measurement(
        self, command: CommandApplication | None = None, *, footprint_edge_margin_m: float = 0.002
    ) -> tuple[PickPlaceMeasurement, dict[str, Any]]:
        """Measure the full task in napkin-local geometry."""
        mujoco = _mujoco()
        pickup, diagnostics = self.measurement(command)
        napkin_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "napkin")
        if napkin_id < 0:
            raise ValueError("MuJoCo model is missing napkin geom")
        napkin_position = np.asarray(self.data.geom_xpos[napkin_id], dtype=np.float64)
        napkin_rotation = np.asarray(self.data.geom_xmat[napkin_id], dtype=np.float64).reshape(3, 3)
        napkin_size = np.asarray(self.model.geom_size[napkin_id], dtype=np.float64)
        cube_body = self.data.body("red_block")
        cube_position = np.asarray(cube_body.xpos, dtype=np.float64)
        cube_rotation = np.asarray(cube_body.xmat, dtype=np.float64).reshape(3, 3)
        half = float(self.model.geom("red_block_geom").size[0])
        local_corners = np.asarray(
            [(x, y, z) for x in (-half, half) for y in (-half, half) for z in (-half, half)],
            dtype=np.float64,
        )
        world_corners = cube_position + local_corners @ cube_rotation.T
        napkin_corners = (world_corners - napkin_position) @ napkin_rotation
        xy_limit = napkin_size[:2] - float(footprint_edge_margin_m)
        footprint_inside = bool(np.all(np.abs(napkin_corners[:, :2]) <= xy_limit + 1e-12))
        support_error = float(np.min(napkin_corners[:, 2]) - napkin_size[2])
        velocity = np.asarray(self.data.qvel[self._block_dof:self._block_dof + 6], dtype=np.float64)
        measurement = PickPlaceMeasurement(
            pickup=pickup,
            cube_footprint_inside=footprint_inside,
            cube_support_error_m=support_error,
            cube_linear_speed_m_s=float(np.linalg.norm(velocity[:3])),
            cube_angular_speed_rad_s=float(np.linalg.norm(velocity[3:])),
            gripper_act=float(self.current_act()[5]),
        )
        diagnostics = {
            **diagnostics,
            "napkin_local_cube_corners": napkin_corners.tolist(),
            "cube_footprint_inside": footprint_inside,
            "cube_support_error_m": support_error,
            "cube_linear_speed_m_s": measurement.cube_linear_speed_m_s,
            "cube_angular_speed_rad_s": measurement.cube_angular_speed_rad_s,
            "gripper_act": measurement.gripper_act,
        }
        return measurement, diagnostics


__all__ = [
    "CommandApplication", "MujocoTaskAdapter", "PrivilegedContactSnapshot",
    "PrivilegedStateSnapshot",
]
