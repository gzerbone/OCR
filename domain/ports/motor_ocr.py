from abc import ABC, abstractmethod

import numpy as np


class MotorOcr(ABC):
    """Contrato para extrair texto de uma imagem."""

    @abstractmethod
    def extrair_texto(self, imagem: np.ndarray) -> str:
        ...
