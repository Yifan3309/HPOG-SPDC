"""离散动作空间：core × mem × timeout = 48 档（ENV_SPEC §1）。

结构对齐 CALO `action_space.py` 的 Configuration/ActionSpace 形态，
但轴换成我们的 core 轴（cpuset 实测），arch 不做、concurrency 由 core 派生。
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

CORE_OPTIONS = [1, 2, 4]
MEM_OPTIONS = [128, 256, 512, 1024]
TIMEOUT_OPTIONS = [60, 120, 300, 900]

N_ACTIONS = len(CORE_OPTIONS) * len(MEM_OPTIONS) * len(TIMEOUT_OPTIONS)


@dataclass(frozen=True)
class Configuration:
    """一个 serverless 资源配置。"""

    core: int
    mem_mb: int
    timeout_s: int

    def as_tuple(self) -> Tuple[int, int, int]:
        return (self.core, self.mem_mb, self.timeout_s)

    def __str__(self) -> str:
        return f"c={self.core},mem={self.mem_mb}MB,to={self.timeout_s}s"


class ActionSpace:
    """平铺索引的动作空间（0..47）。"""

    def __init__(
        self,
        core_options: List[int] = None,
        mem_options: List[int] = None,
        timeout_options: List[int] = None,
    ):
        self.core_options = sorted(core_options or CORE_OPTIONS)
        self.mem_options = sorted(mem_options or MEM_OPTIONS)
        self.timeout_options = sorted(timeout_options or TIMEOUT_OPTIONS)

        self.configurations: List[Configuration] = []
        self.action_to_config: Dict[int, Configuration] = {}
        i = 0
        for c in self.core_options:
            for m in self.mem_options:
                for t in self.timeout_options:
                    cfg = Configuration(c, m, t)
                    self.configurations.append(cfg)
                    self.action_to_config[i] = cfg
                    i += 1
        self.config_to_action = {cfg.as_tuple(): idx for idx, cfg in enumerate(self.configurations)}

    @property
    def n_actions(self) -> int:
        return len(self.configurations)

    def get_configuration(self, action: int) -> Configuration:
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action 越界: {action} (0..{self.n_actions - 1})")
        return self.action_to_config[action]

    def get_action_id(self, core: int, mem_mb: int, timeout_s: int) -> int:
        return self.config_to_action[(core, mem_mb, timeout_s)]


CONFIG = ActionSpace()
