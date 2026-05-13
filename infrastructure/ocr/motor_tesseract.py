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


class MotorTesseractComPreprocessamento(MotorOcr):
    """
    Decorator sobre MotorOcr que aplica o pipeline de pré-processamento
    antes de delegar a extração de texto ao motor interno.

    Permite que os casos de uso (extrair_texto_de_imagem, extrair_texto_de_pdf)
    permaneçam inalterados: basta injetar esta classe no lugar de MotorTesseract
    para que o pré-processamento seja executado automaticamente em cada chamada.
    """

    def __init__(self, motor: MotorOcr, config: "ConfiguracaoPipeline") -> None:  # type: ignore[name-defined]
        self._motor = motor
        self._config = config

    def extrair_texto(self, imagem: np.ndarray) -> str:
        # Import local para evitar dependência circular no nível de módulo
        from infrastructure.ocr.preprocessamento.pipeline import preprocessar_imagem
        imagem_processada = preprocessar_imagem(imagem, self._config)
        return self._motor.extrair_texto(imagem_processada)
