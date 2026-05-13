import io
from pathlib import Path
from typing import List

import cv2
import fitz  # pymupdf
import numpy as np

from domain.ports.conversor_pdf import ConversorPdf


class ConversorPymupdf(ConversorPdf):
    
    def __init__(self, zoom: float = 4.0):
        # Um zoom de 4x transforma 72 DPI em 288 DPI, ideal para OCR
        self.matrix = fitz.Matrix(zoom, zoom)
    
    def converter(self, caminho_pdf: Path) -> List[np.ndarray]:
        imagens = []
        
        #abrimos o pdf
        with fitz.open(caminho_pdf) as pdf:
            for pagina in pdf:
                #renderiza a página para um mapa de pixels com o zoom desejado
                pix = pagina.get_pixmap(matrix=self.matrix)
                
                # converte os bytes brutos do pixmap para um array numpy (RGB)
                # pix.samples contem os bytes, pix.n é o numero de canais (3 para RGB)
                imagem_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, pix.n
                )

                # PyMuPDF retorna RGB — o restante do pipeline (OpenCV) espera BGR
                if pix.n == 3:
                    imagem = cv2.cvtColor(imagem_rgb, cv2.COLOR_RGB2BGR)
                elif pix.n == 4:
                    imagem = cv2.cvtColor(imagem_rgb, cv2.COLOR_RGBA2BGR)
                else:
                    imagem = imagem_rgb

                imagens.append(imagem)
        return imagens
        