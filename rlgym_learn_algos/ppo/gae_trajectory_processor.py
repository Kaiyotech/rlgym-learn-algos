from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import torch
from numpy import ndarray
from pydantic import BaseModel
from rlgym.api import ActionType, AgentID, ObsType, RewardType

from rlgym_learn_algos.stateful_functions import (
    BatchRewardTypeNumpyConverter,
    BatchRewardTypeSimpleNumpyConverter,
)
from rlgym_learn_algos.util.running_stats import WelfordRunningStat

from ..ppo import RustDerivedGAETrajectoryProcessorConfig, RustGAETrajectoryProcessor
from .trajectory_processor import TRAJECTORY_PROCESSOR_FILE, TrajectoryProcessor


class GAETrajectoryProcessorConfigModel(BaseModel, extra="forbid"):
    gamma: float = 0.99
    lmbda: float = 0.95
    standardize_returns: bool = True
    max_returns_per_stats_increment: int = 150


@dataclass
class GAETrajectoryProcessorData:
    average_reward: float
    average_undiscounted_episodic_return: float
    average_return: float
    return_standard_deviation: float


def _check_fake_trajectories(trajectories):
    if os.environ.get("RLGYM_LEARN_CHECK_FAKE_TRAJECTORIES") != "1":
        return
    env_n_actions = os.environ.get("RLGYM_LEARN_FAKE_N_ACTIONS")
    n_actions_override = int(env_n_actions) if env_n_actions is not None else None
    for traj_idx, traj in enumerate(trajectories):
        agent_id_str = str(traj.agent_id)
        is_blue = "blue" in agent_id_str
        is_orange = "orange" in agent_id_str
        if not (is_blue or is_orange):
            continue
        obs_list = traj.obs_list
        action_list = traj.action_list
        reward_list = traj.reward_list
        log_probs = traj.log_probs
        num_steps = min(len(obs_list), len(action_list), len(reward_list), len(log_probs))
        prev_orange_v = None
        prev_blue_v = None

        # Determine discrete action space size.
        # Prefer explicit env override because partial trajectories may not contain the max action index.
        if n_actions_override is not None:
            n_actions = n_actions_override
        else:
            max_action_in_traj = None
            for a in action_list:
                if isinstance(a, (list, tuple)) and a:
                    a0 = a[0]
                else:
                    a0 = a.item() if hasattr(a, "item") else a
                try:
                    a0_val = float(a0)
                except Exception:
                    continue
                if max_action_in_traj is None or a0_val > max_action_in_traj:
                    max_action_in_traj = a0_val
            n_actions = int(max_action_in_traj) + 1 if max_action_in_traj is not None else None
        for step in range(num_steps):
            obs = obs_list[step]
            action = action_list[step]
            reward = reward_list[step]

            obs_arr = np.asarray(obs)
            if obs_arr.size == 0:
                continue
            flat = obs_arr.ravel()
            v = float(flat[0])
            if not np.all(flat == v):
                continue

            # Extract scalar action, reward, and log_prob
            if isinstance(action, (list, tuple)) and action:
                a_scalar = action[0]
            else:
                a_scalar = action.item() if hasattr(action, "item") else action
            try:
                a_val = float(a_scalar)
            except Exception:
                a_val = a_scalar

            r_scalar = reward.item() if hasattr(reward, "item") else reward
            try:
                r_val = float(r_scalar)
            except Exception:
                r_val = r_scalar

            log_prob = log_probs[step]
            lp_scalar = log_prob.item() if hasattr(log_prob, "item") else log_prob
            try:
                lp_val = float(lp_scalar)
            except Exception:
                lp_val = lp_scalar

            # obs encodes v at index 0; get_action uses abs(v) to compute action index.
            abs_int_v = int(abs(round(v)))
            if abs_int_v < 1:
                abs_int_v = 1

            if is_blue:
                # Blue: obs_value should be positive and increase by 1 each step,
                # but the episode may be partial so we do not require it to start at 1.
                if v <= 0.0:
                    print("Fake trajectory mismatch detected (blue obs sign)")
                    print(f"trajectory_index={traj_idx}, step={step}")
                    print(f"agent_id={traj.agent_id}")
                    print(f"obs_value={v}, expected_positive=True")
                    raise RuntimeError("Fake trajectory pattern mismatch (blue obs sign)")
                if prev_blue_v is not None and abs(v - (prev_blue_v + 1.0)) > 1e-5:
                    print("Fake trajectory mismatch detected (blue obs progression)")
                    print(f"trajectory_index={traj_idx}, step={step}")
                    print(f"agent_id={traj.agent_id}")
                    print(
                        f"prev_obs_value={prev_blue_v}, current_obs_value={v}, expected_current={prev_blue_v + 1.0}"
                    )
                    raise RuntimeError("Fake trajectory pattern mismatch (blue obs progression)")
                prev_blue_v = v

                if n_actions is not None and n_actions > 0:
                    exp_action = (abs_int_v - 1) % n_actions
                else:
                    exp_action = abs_int_v - 1
                exp_reward = v
            else:
                # Orange: obs_value should be negative and decrease by 1 each step,
                # but the episode may be partial so we do not require it to start at -1.
                if v >= 0.0:
                    print("Fake trajectory mismatch detected (orange obs sign)")
                    print(f"trajectory_index={traj_idx}, step={step}")
                    print(f"agent_id={traj.agent_id}")
                    print(f"obs_value={v}, expected_negative=True")
                    raise RuntimeError("Fake trajectory pattern mismatch (orange obs sign)")
                if prev_orange_v is not None and abs(v - (prev_orange_v - 1.0)) > 1e-5:
                    print("Fake trajectory mismatch detected (orange obs progression)")
                    print(f"trajectory_index={traj_idx}, step={step}")
                    print(f"agent_id={traj.agent_id}")
                    print(f"prev_obs_value={prev_orange_v}, current_obs_value={v}, expected_current={prev_orange_v - 1.0}")
                    raise RuntimeError("Fake trajectory pattern mismatch (orange obs progression)")
                prev_orange_v = v

                if n_actions is not None and n_actions > 0:
                    highest_idx = n_actions - 1
                    exp_action = highest_idx - ((abs_int_v - 1) % n_actions)
                else:
                    exp_action = None
                exp_reward = v

            a_cmp = int(round(a_val)) if isinstance(a_val, (int, float)) else a_val
            if (
                abs(lp_val - v) > 1e-5
                or (exp_action is not None and a_cmp != exp_action)
                or abs(r_val - exp_reward) > 1e-5
            ):
                print("Fake trajectory mismatch detected")
                print(f"trajectory_index={traj_idx}, step={step}")
                print(f"agent_id={traj.agent_id}")
                print(f"obs_value={v}")
                print(f"action={action}, reward={reward}, log_prob={log_prob}")
                print(
                    f"expected_action={exp_action}, expected_reward={exp_reward}, expected_log_prob={v}"
                )
                raise RuntimeError("Fake trajectory pattern mismatch")


def _debug_walk_trajectories(trajectories):
    if os.environ.get("RLGYM_LEARN_DEBUG_TRAJECTORIES") != "1":
        return
    for traj_idx, traj in enumerate(trajectories):
        print(f"\nTrajectory {traj_idx}, agent_id={traj.agent_id}")
        obs_list = traj.obs_list
        action_list = traj.action_list
        reward_list = traj.reward_list
        log_probs = traj.log_probs
        num_steps = min(len(obs_list), len(action_list), len(reward_list), len(log_probs))
        step = 0
        while step < num_steps:
            obs = obs_list[step]
            action = action_list[step]
            reward = reward_list[step]
            log_prob = log_probs[step]
            print(
                f"step={step}, obs={obs}, action={action}, reward={reward}, log_prob={log_prob}"
            )
            cmd = input("[Enter=next step, n=next trajectory, q=quit] ").strip().lower()
            if cmd == "q":
                return
            if cmd == "n":
                break
            step += 1


class GAETrajectoryProcessor(
    TrajectoryProcessor[
        GAETrajectoryProcessorConfigModel,
        AgentID,
        ObsType,
        ActionType,
        RewardType,
        GAETrajectoryProcessorData,
    ]
):
    def __init__(
        self,
        batch_reward_type_numpy_converter: BatchRewardTypeNumpyConverter[
            RewardType
        ] = BatchRewardTypeSimpleNumpyConverter(),
    ):
        """
        :param batch_reward_type_numpy_converter: BatchRewardTypeNumpyConverter instance
        """
        self.return_stats = WelfordRunningStat(1)
        self.rust_gae_trajectory_processor: RustGAETrajectoryProcessor[
            AgentID, ObsType, ActionType, RewardType
        ] = RustGAETrajectoryProcessor(
            batch_reward_type_numpy_converter,
        )

    def process_trajectories(self, trajectories):
        _check_fake_trajectories(trajectories)
        _debug_walk_trajectories(trajectories)
        return_std = self.return_stats.std[0] if self.standardize_returns else 1
        (
            agent_id_list,
            observation_list,
            action_list,
            log_probs,
            value_preds,
            advantage_array,
            return_array,
            avg_reward,
            avg_undiscounted_return,
        ) = self.rust_gae_trajectory_processor.process_trajectories(
            trajectories, return_std
        )

        if self.standardize_returns:
            # Update the running statistics about the returns.
            n_to_increment = min(
                self.max_returns_per_stats_increment, len(return_array)
            )

            for sample in return_array[:n_to_increment]:
                self.return_stats.update(sample)
        trajectory_processor_data = GAETrajectoryProcessorData(
            average_reward=avg_reward,
            average_undiscounted_episodic_return=avg_undiscounted_return,
            average_return=return_array.mean(),
            return_standard_deviation=return_array.std(),
        )
        return (
            (
                agent_id_list,
                observation_list,
                action_list,
                log_probs.to(device=self.device),
                value_preds.to(device=self.device),
                torch.from_numpy(advantage_array).to(device=self.device),
            ),
            trajectory_processor_data,
        )

    def validate_config(self, config_obj):
        return GAETrajectoryProcessorConfigModel.model_validate(config_obj)

    def load(self, config):
        self.gamma = config.trajectory_processor_config.gamma
        self.lmbda = config.trajectory_processor_config.lmbda
        self.standardize_returns = (
            config.trajectory_processor_config.standardize_returns
        )
        self.max_returns_per_stats_increment = (
            config.trajectory_processor_config.max_returns_per_stats_increment
        )
        self.agent_controller_name = config.agent_controller_name
        self.dtype = config.dtype
        self.device = config.device
        self.checkpoint_load_folder = config.checkpoint_load_folder
        if self.checkpoint_load_folder is not None:
            self._load_from_checkpoint()
        self.rust_gae_trajectory_processor.load(
            RustDerivedGAETrajectoryProcessorConfig(
                self.gamma, self.lmbda, np.dtype(str(self.dtype)[6:])
            )
        )

    def _load_from_checkpoint(self):
        try:
            with open(
                os.path.join(self.checkpoint_load_folder, TRAJECTORY_PROCESSOR_FILE),
                "rt",
            ) as f:
                state = json.load(f)
            self.return_stats.load_state_dict(state["return_running_stats"])
        except FileNotFoundError:
            print(
                f"{self.agent_controller_name}: Tried to load trajectory processor from checkpoint using the trajectory processor file at location {str(os.path.join(self.checkpoint_load_folder, TRAJECTORY_PROCESSOR_FILE))}, but there is no such file! Running stats will be initialized as if this were a new run instead."
            )

    def save_checkpoint(self, folder_path):
        state = {
            "return_running_stats": self.return_stats.state_dict(),
        }
        with open(
            os.path.join(folder_path, TRAJECTORY_PROCESSOR_FILE),
            "wt",
        ) as f:
            json.dump(state, f, indent=4)
