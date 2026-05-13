import os

import cv2
import fitz  # PyMuPDF
import numpy as np


def converter_para_cinza(
    imagem: np.ndarray,
    metodo: str = "padrao"
) -> np.ndarray:
    """
    Converte imagem colorida para escala de cinza.

    Parâmetros:
        imagem: array BGR do OpenCV
        metodo: "padrao" usa luminosidade perceptual (recomendado para OCR)
                "media"  usa média simples dos canais (geralmente pior)

    Retorna:
        Array 2D em escala de cinza
    """

    if metodo == "padrao":
        # cv2.COLOR_BGR2GRAY aplica a fórmula perceptual
        # Esta é a conversão padrão e recomendada para OCR
        imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

    elif metodo == "media":
        # Média simples: não recomendada, apenas para estudo comparativo
        # np.mean no eixo 2 (canais) calcula a média B+G+R para cada pixel
        imagem_cinza = np.mean(imagem, axis=2).astype(np.uint8)

    else:
        raise ValueError(f"Método desconhecido: {metodo}")

    return imagem_cinza


def pdf_para_imagens(
    caminho_pdf: str,
    dpi: int = 300,
    pasta_saida: str = "imagens_extraidas"
) -> list[str]:
    """
    Converte cada página de um PDF em imagem de alta resolução salva em disco.
    DPI alto = melhor OCR, mas arquivo maior e processamento mais lento.

    Parâmetros:
        caminho_pdf: path do arquivo PDF
        dpi: resolução da imagem gerada (recomendado: 300)
             150 = rápido mas qualidade reduzida
             300 = padrão para OCR profissional
             600 = excelente qualidade, arquivo grande
        pasta_saida: onde salvar as imagens

    Retorna:
        Lista com os caminhos das imagens geradas
    """
    os.makedirs(pasta_saida, exist_ok=True)

    caminhos_imagens = []

    # Abrir o PDF com PyMuPDF
    documento_pdf = fitz.open(caminho_pdf)

    print(f"📄 PDF aberto: {len(documento_pdf)} páginas")

    for numero_pagina in range(len(documento_pdf)):
        pagina = documento_pdf[numero_pagina]

        # Matrix define o fator de zoom baseado no DPI
        # 72 é o DPI padrão do PDF — dividimos nosso DPI por 72 para obter o zoom
        fator_zoom = dpi / 72
        matriz_transformacao = fitz.Matrix(fator_zoom, fator_zoom)

        # Renderiza a página como imagem (pixmap)
        # alpha=False: sem canal de transparência (mais eficiente para OCR)
        pixmap = pagina.get_pixmap(matrix=matriz_transformacao, alpha=False)

        # Salvar como PNG (sem compressão com perda, ideal para OCR)
        caminho_imagem = os.path.join(
            pasta_saida,
            f"pagina_{numero_pagina + 1:03d}.png"  # zero-padding: 001, 002...
        )
        pixmap.save(caminho_imagem)
        caminhos_imagens.append(caminho_imagem)

        print(f"   ✅ Página {numero_pagina + 1}: {pixmap.width}x{pixmap.height}px")

    documento_pdf.close()
    return caminhos_imagens
