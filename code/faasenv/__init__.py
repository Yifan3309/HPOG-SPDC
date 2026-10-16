"""FaaS 资源供给仿真环境（v1）。

设计规格：docs/ENV_SPEC.md（冻结稿）。
借鉴来源（均已在文件头注明）：
  - 实例状态机语义 ← simfaas (pacslab)
  - 成本公式 / switch·adaptation penalty ← CALO rl_optimizer
  - 负载 pattern ← faas-sim requestgen
"""

from .action_space import ActionSpace, CONFIG
from .profiles import load_profiles, build_profiles_if_missing
from .service_model import ServiceModel
from .env import ServerlessProvisioningEnv

__all__ = [
    "ActionSpace",
    "CONFIG",
    "load_profiles",
    "build_profiles_if_missing",
    "ServiceModel",
    "ServerlessProvisioningEnv",
]
