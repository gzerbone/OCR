from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from application.use_cases.extrair_texto_de_imagem import extrair_texto_de_imagem
from domain.entities.resultado_extracao import ResultadoExtracao


def test_extrair_texto_retorna_resultado_preenchido():
    imagem_falsa = np.zeros((100, 100, 3), dtype=np.uint8)
    caminho = Path("img/receita_1.jpg")

    carregador = MagicMock()
    carregador.carregar.return_value = imagem_falsa

    motor = MagicMock()
    motor.extrair_texto.return_value = "Texto de exemplo"

    resultado = extrair_texto_de_imagem(caminho, carregador, motor)

    assert isinstance(resultado, ResultadoExtracao)
    assert resultado.texto == "Texto de exemplo"
    assert resultado.caminho_origem == caminho
    carregador.carregar.assert_called_once_with(caminho)
    motor.extrair_texto.assert_called_once_with(imagem_falsa)
