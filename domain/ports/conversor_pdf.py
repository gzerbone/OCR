from abc import ABC, abstractmethod
from pathlib import Path
from typing import List

import numpy as np


class ConversorPdf(ABC):
    """
    Contrato para converter um arquivo PDF em uma lista de imagens (uma por página).

    Implemente esta interface em infraestrutura/pdf/ usando pymupdf.
    Consulte infraestrutura/pdf/README.md para as opções recomendadas.
    """

    @abstractmethod
    def converter(self, caminho_pdf: Path) -> List[np.ndarray]:
        ...
