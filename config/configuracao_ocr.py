from dataclasses import dataclass
from typing import Optional


@dataclass
class ConfiguracaoOcr:
    """Centraliza as configurações do pipeline OCR e conversão de PDF."""

    idioma: str = "por"
    caminho_tesseract: Optional[str] = None

    # Resolução usada ao converter PDF → imagem (quanto maior, mais detalhado e lento)
    dpi_pdf: int = 300
