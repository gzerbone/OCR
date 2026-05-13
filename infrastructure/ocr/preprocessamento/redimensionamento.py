import cv2
import numpy as np


def redimensionar_para_ocr(
    imagem: np.ndarray,
    largura_alvo: int = 2480  # equivalente a A4 em 300 DPI
) -> np.ndarray:
    """
    Redimensiona imagem mantendo proporção.
    Upscaling melhora OCR em imagens pequenas.

    Parâmetros:
        imagem: array da imagem
        largura_alvo: largura final em pixels

    IMPORTANTE: apenas upscaling faz sentido para OCR
    (ampliar imagem pequena). Reduzir imagens grandes
    geralmente piora o OCR.
    """
    altura_atual, largura_atual = imagem.shape[:2]

    # Calcular fator de escala mantendo proporção
    fator_escala = largura_alvo / largura_atual
    altura_nova = int(altura_atual * fator_escala)

    # INTER_CUBIC: interpolação bicúbica — melhor qualidade para upscaling
    # INTER_LINEAR: mais rápido, qualidade ligeiramente inferior
    # INTER_LANCZOS4: máxima qualidade, mais lento
    # NUNCA use INTER_NEAREST para texto (cria degraus nas bordas das letras)
    imagem_redimensionada = cv2.resize(
        imagem,
        (largura_alvo, altura_nova),
        interpolation=cv2.INTER_CUBIC
    )

    print(f"📐 Redimensionado: {largura_atual}x{altura_atual} → "
          f"{largura_alvo}x{altura_nova} (fator: {fator_escala:.2f}x)")

    return imagem_redimensionada
