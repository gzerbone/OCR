from pathlib import Path

import cv2
import numpy as np

from domain.ports.carregador_imagem import CarregadorImagem


class CarregadorOpenCV(CarregadorImagem):
    """Carrega imagens usando OpenCV — funciona bem no Windows com caminhos Unicode."""

    def carregar(self, caminho: Path) -> np.ndarray:
        # np.fromfile + imdecode evita problemas com caminhos Unicode no Windows
        dados = np.fromfile(str(caminho), dtype=np.uint8)
        imagem = cv2.imdecode(dados, cv2.IMREAD_COLOR)
        if imagem is None:
            raise FileNotFoundError(f"Não foi possível carregar a imagem: {caminho}")
        return imagem
