import cv2
import numpy as np


def aplicar_suavizacao(
    imagem: np.ndarray,
    tipo: str = "gaussiano",
    intensidade: int = 3
) -> np.ndarray:
    """
    Aplica filtro de suavização para redução de ruído.
    DEVE ser aplicado ANTES do threshold para melhores resultados.

    Parâmetros:
        imagem:      array em escala de cinza ou colorido
        tipo:        "media", "gaussiano", "mediana", "bilateral"
        intensidade: tamanho do kernel (deve ser ÍMPAR: 3, 5, 7...)
                     Maior = mais suave, mas perde mais detalhes

    Retorna:
        Imagem suavizada
    """

    # Garantir que a intensidade é ímpar (requisito do OpenCV)
    if intensidade % 2 == 0:
        intensidade += 1
        print(f"   ⚠️  Intensidade ajustada para {intensidade} (deve ser ímpar)")

    if tipo == "media":
        # Média simples: cada pixel = média dos vizinhos
        # Rápido mas borra bordas do texto
        # ksize = (largura, altura) do kernel — sempre use valores iguais para blur uniforme
        imagem_suave = cv2.blur(imagem, ksize=(intensidade, intensidade))

    elif tipo == "gaussiano":
        # Média ponderada gaussiana: preserva melhor as bordas que a média simples
        # sigmaX=0 → OpenCV calcula automaticamente o desvio padrão baseado no ksize
        # RECOMENDADO como primeiro passo em pipelines de OCR
        imagem_suave = cv2.GaussianBlur(
            imagem,
            ksize=(intensidade, intensidade),
            sigmaX=0  # calculado automaticamente
        )

    elif tipo == "mediana":
        # Substitui cada pixel pela MEDIANA dos vizinhos
        # EXTREMAMENTE eficaz para ruído salt-and-pepper (pontos pretos/brancos aleatórios)
        # Comum em fotos de celular de baixa qualidade
        # PRESERVA BORDAS melhor que média ou gaussiano
        imagem_suave = cv2.medianBlur(imagem, ksize=intensidade)

    elif tipo == "bilateral":
        # O mais sofisticado: suaviza regiões homogêneas MAS PRESERVA BORDAS
        # Analisa tanto a distância espacial quanto a DIFERENÇA DE COR
        # Pixels com cor muito diferente do central não influenciam tanto
        #
        # Ideal para: imagens com muito ruído mas texto bem definido
        # Problema: MUITO mais lento que os outros
        #
        # d=9: diâmetro da vizinhança considerada
        # sigmaColor=75: quão diferentes podem ser os pixels para ainda influenciar
        # sigmaSpace=75: quanto a distância espacial importa
        imagem_suave = cv2.bilateralFilter(
            imagem,
            d=intensidade,
            sigmaColor=75,
            sigmaSpace=75
        )

    else:
        raise ValueError(f"Tipo desconhecido: {tipo}")

    return imagem_suave