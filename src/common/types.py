from enum import Enum
from typing import Literal, Union
from pathlib import Path
from dataclasses import dataclass

class MediaType(Enum):
  TEXT = 1
  AUDIO = 2
  IMAGE = 3


class PromptType(Enum):
  PASSAGE = 1,
  QUERY = 2
Content = Union[str, Path, bytes]
@dataclass
class DenseEmbeddingInput:
    content: Content
    media_type: MediaType 
    prompt_type: PromptType | None = None
