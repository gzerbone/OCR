import numpy as np
import pytesseract

from config.configuracao_ocr import ConfiguracaoOcr
from domain.ports.motor_ocr import MotorOcr


class MotorTesseract(MotorOcr):
    """Executa OCR usando pytesseract como backend do Tesseract."""

    def __init__(self, configuracao: ConfiguracaoOcr) -> None:
        if configuracao.caminho_tesseract:
            pytesseract.pytesseract.tesseract_cmd = configuracao.caminho_tesseract
        self._idioma = configuracao.idioma

    @classmethod
    def a_partir_da_configuracao(cls, configuracao: ConfiguracaoOcr) -> "MotorTesseract":
        return cls(configuracao)

    def extrair_texto(self, imagem: np.ndarray) -> str:
        return pytesseract.image_to_string(imagem, lang=self._idioma)
