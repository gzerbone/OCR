from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class CarregadorImagem(ABC):
    """Contrato para carregar uma imagem do disco e retorná-la como array."""

    @abstractmethod
    def carregar(self, caminho: Path) -> np.ndarray:
        ...
