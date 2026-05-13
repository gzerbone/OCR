import numpy as np
import cv2


def aplicar_threshold(
    imagem_cinza: np.ndarray,
    tipo: str = "otsu",
    valor_threshold: int = 128,
    tamanho_bloco: int = 11,
    constante_c: int = 2
) -> np.ndarray:
    """
    Aplica binarização na imagem em escala de cinza.

    Parâmetros:
        imagem_cinza:    array 2D em escala de cinza
        tipo:            "simples", "adaptativo_media",
                         "adaptativo_gaussiano", "otsu"
        valor_threshold: usado apenas no threshold simples (0-255)
        tamanho_bloco:   para adaptativo — tamanho da vizinhança
                         (deve ser ÍMPAR: 3, 5, 7, 9, 11...)
        constante_c:     para adaptativo — valor subtraído da média
                         (ajusta a sensibilidade)

    Retorna:
        Imagem binarizada (apenas 0 e 255)
    """

    if tipo == "simples":
        # THRESH_BINARY: pixels acima do threshold → 255 (branco)
        #                pixels abaixo             → 0 (preto)
        # cv2.threshold retorna dois valores: (threshold_usado, imagem)
        _, imagem_binaria = cv2.threshold(
            imagem_cinza,
            valor_threshold,  # nosso ponto de corte manual
            255,              # valor máximo (branco)
            cv2.THRESH_BINARY
        )

    elif tipo == "otsu":
        # Otsu encontra automaticamente o melhor threshold
        # O "_" captura o valor encontrado pelo Otsu (podemos imprimir para aprender)
        threshold_otsu, imagem_binaria = cv2.threshold(
            imagem_cinza,
            0,                          # ignorado quando usamos THRESH_OTSU
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU  # combinação de flags
        )
        print(f"   🎯 Threshold encontrado pelo Otsu: {threshold_otsu:.0f}")

    elif tipo == "adaptativo_gaussiano":
        # ADAPTIVE_THRESH_GAUSSIAN_C: o threshold de cada pixel é calculado
        # como a média PONDERADA (gaussiana) dos pixels vizinhos
        # menos a constante C.
        #
        # Por que gaussiano é melhor que média simples para OCR?
        # Porque os pixels mais próximos têm mais influência,
        # capturando melhor a iluminação local.
        imagem_binaria = cv2.adaptiveThreshold(
            imagem_cinza,
            255,                                # valor máximo
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,     # método de cálculo do threshold local
            cv2.THRESH_BINARY,                  # tipo de binarização
            tamanho_bloco,  # tamanho da vizinhança (ex: 11 = janela 11x11 pixels)
            constante_c     # constante subtraída: valores maiores = mais sensível a texto fino
        )

    elif tipo == "adaptativo_media":
        # ADAPTIVE_THRESH_MEAN_C: threshold local = média simples da vizinhança - C
        # Geralmente produz mais ruído que o gaussiano para documentos
        imagem_binaria = cv2.adaptiveThreshold(
            imagem_cinza,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            tamanho_bloco,
            constante_c
        )

    else:
        raise ValueError(f"Tipo de threshold desconhecido: {tipo}")

    return imagem_binaria
