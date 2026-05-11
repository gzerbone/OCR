from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ResultadoExtracao:
    """Representa o resultado de uma extração de texto de uma página/imagem."""

    texto: str
    caminho_origem: Path
    pagina: int = 1
    metadados: dict = field(default_factory=dict)
