"""
Pacote de pré-processamento de imagens para OCR.

Expõe a API pública do pipeline de forma centralizada para que os
consumidores não precisem conhecer a estrutura interna dos módulos.
"""

from infrastructure.ocr.preprocessamento.binarizacao import aplicar_threshold
from infrastructure.ocr.preprocessamento.conversor import (
    converter_para_cinza, pdf_para_imagens)
from infrastructure.ocr.preprocessamento.filtros import aplicar_suavizacao
from infrastructure.ocr.preprocessamento.morfologia import aplicar_morfologia
from infrastructure.ocr.preprocessamento.pipeline import (
    ConfiguracaoPipeline, executar_pipeline_ocr, preprocessar_imagem)
from infrastructure.ocr.preprocessamento.redimensionamento import \
    redimensionar_para_ocr

__all__ = [
    # Pipeline principal
    "ConfiguracaoPipeline",
    "preprocessar_imagem",
    "executar_pipeline_ocr",
    # Etapas individuais
    "converter_para_cinza",
    "pdf_para_imagens",
    "aplicar_suavizacao",
    "aplicar_threshold",
    "aplicar_morfologia",
    "redimensionar_para_ocr",
]
