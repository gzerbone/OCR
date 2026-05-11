from pathlib import Path

from domain.entities.resultado_extracao import ResultadoExtracao
from domain.ports.carregador_imagem import CarregadorImagem
from domain.ports.motor_ocr import MotorOcr


def extrair_texto_de_imagem(
    caminho: Path,
    carregador: CarregadorImagem,
    motor: MotorOcr,
) -> ResultadoExtracao:
    """
    Caso de uso: carrega uma imagem e extrai o texto via OCR.

    Recebe as dependências por injeção, o que permite trocar a implementação
    (ex.: substituir OpenCV por Pillow) sem alterar esta função.
    """
    imagem = carregador.carregar(caminho)
    texto = motor.extrair_texto(imagem)
    return ResultadoExtracao(texto=texto, caminho_origem=caminho)
