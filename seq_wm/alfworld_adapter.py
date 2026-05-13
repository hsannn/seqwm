"""
ALFWorld environment adapter for SequentialWM.
Ported from AgentMark's adapter with minimal changes.
"""

import os
import re
import logging
from typing import Tuple, List, Dict, Optional

logger = logging.getLogger(__name__)

TASK_TYPES = {
    1: "pick_and_place_simple",
    2: "look_at_obj_in_light",
    3: "pick_clean_then_place_in_recep",
    4: "pick_heat_then_place_in_recep",
    5: "pick_cool_then_place_in_recep",
    6: "pick_two_obj_and_place",
}

TASK_TYPE_MAX_STEPS = {
    "pick_and_place_simple": 15,
    "look_at_obj_in_light": 25,
    "pick_clean_then_place_in_recep": 30,
    "pick_heat_then_place_in_recep": 35,
    "pick_cool_then_place_in_recep": 35,
    "pick_two_obj_and_place": 35,
    "pick_and_place_with_movable_recep": 40,
}

TASK_TYPE_PREFIXES = {
    "pick_clean_then_place": "clean",
    "pick_heat_then_place": "heat",
    "pick_cool_then_place": "cool",
    "pick_two_obj": "puttwo",
    "pick_and_place": "put",
    "look_at_obj": "examine",
}


def filter_observational_commands(commands: List[str]) -> List[str]:
    filtered = [
        cmd for cmd in commands
        if not cmd.startswith("look")
        and not cmd.startswith("inventory")
        and not cmd.startswith("examine")
    ]
    return filtered if filtered else commands


class ALFWorldAdapter:

    def __init__(self, config_path: str, train_eval: str = "eval_in_distribution"):
        import yaml
        from alfworld.agents.environment import get_environment

        if not os.path.isabs(config_path):
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            config_path = os.path.join(project_root, config_path)

        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.train_eval = train_eval
        AlfredTWEnv = get_environment(self.config["env"]["type"])
        self.alfred_env = AlfredTWEnv(self.config, train_eval=train_eval)
        self.game_files = self.alfred_env.game_files
        self.env = self.alfred_env.init_env(batch_size=1)
        logger.info(f"ALFWorld initialized: {train_eval}, {len(self.game_files)} tasks")

    def reset(self, game_idx: int) -> Tuple[str, List[str]]:
        game_file = self.game_files[game_idx]
        if hasattr(self.env, "batch_env") and self.env.batch_env is not None:
            self.env.batch_env.close()
        self.env.batch_env.load([game_file])
        self.env.last_commands = [None] * self.env.batch_size
        obs, info = self.env.batch_env.reset()
        self.env.obs = obs
        observation = obs[0]
        commands = filter_observational_commands(info["admissible_commands"][0])
        return observation, commands

    def step(self, action: str) -> Tuple[str, List[str], float, bool]:
        obs, scores, dones, infos = self.env.step([action])
        observation = obs[0]
        reward = scores[0]
        done = dones[0]
        commands = filter_observational_commands(infos["admissible_commands"][0])
        return observation, commands, reward, done

    def get_num_games(self) -> int:
        return len(self.game_files)

    def get_task_type(self, game_idx: int) -> str:
        game_file = self.game_files[game_idx]
        for task_name in TASK_TYPES.values():
            if task_name in game_file:
                return task_name
        return "unknown"

    def get_prompt_type(self, game_idx: int) -> str:
        game_file = self.game_files[game_idx]
        for prefix, ptype in TASK_TYPE_PREFIXES.items():
            if prefix in game_file:
                return ptype
        return "put"

    def get_max_steps(self, game_idx: int) -> int:
        task_type = self.get_task_type(game_idx)
        return TASK_TYPE_MAX_STEPS.get(task_type, 50)

    def close(self):
        if hasattr(self, "env") and self.env is not None:
            self.env = None
