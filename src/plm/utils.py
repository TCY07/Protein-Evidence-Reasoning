# Model Constants
IGNORE_INDEX = -100

from typing import Optional
from dataclasses import dataclass, field


@dataclass
class ModelArguments:
    llm_name_or_path: Optional[str] = field(default=None)
