import numpy as np
import cv2

def aplicar_morfologia(
    imagem_binaria: np.ndarray,
    operacao: str,
    tamanho_kernel: int = 3,
    forma_kernel: str = "retangular",
    iteracoes: int = 1
) -> np.ndarray:
    """
    Aplica operação morfológica em imagem binarizada.

    Parâmetros:
        imagem_binaria: array 2D binarizado (0 e 255)
        operacao: "erosao", "dilatacao", "abertura",
                  "fechamento", "gradiente", "tophat", "blackhat"
        tamanho_kernel: tamanho do elemento estruturante
        forma_kernel: "retangular", "eliptico", "cruz"
        iteracoes: quantas vezes repetir a operação

    Retorna:
        Imagem após operação morfológica
    """

    # --- CRIAR ELEMENTO ESTRUTURANTE ---
    tamanho = (tamanho_kernel, tamanho_kernel)

    formas_disponiveis = {
        "retangular": cv2.MORPH_RECT,
        "eliptico":   cv2.MORPH_ELLIPSE,
        "cruz":       cv2.MORPH_CROSS,
    }

    if forma_kernel not in formas_disponiveis:
        raise ValueError(f"Forma desconhecida: {forma_kernel}")

    # cv2.getStructuringElement cria a matriz do kernel
    kernel = cv2.getStructuringElement(
        formas_disponiveis[forma_kernel],
        tamanho
    )

    # --- APLICAR OPERAÇÃO ---
    operacoes_morfologicas = {

        # EROSÃO: remove pixels nas bordas dos objetos
        # Efeito: texto fica mais fino, pontos pequenos desaparecem
        # Útil para: remover ruído fino, separar letras grudadas
        # Cuidado: texto muito fino pode desaparecer!
        "erosao": lambda img: cv2.erode(img, kernel, iterations=iteracoes),

        # DILATAÇÃO: adiciona pixels nas bordas dos objetos
        # Efeito: texto fica mais grosso, buracos são preenchidos
        # Útil para: preencher buracos no texto, engrossar fontes finas
        # Cuidado: letras podem se grudar em texto denso!
        "dilatacao": lambda img: cv2.dilate(img, kernel, iterations=iteracoes),

        # ABERTURA: erosão seguida de dilatação
        # Efeito: remove ruído pequeno SEM alterar objetos grandes
        # Útil para: limpar ruído de fundo preservando o texto
        # Regra de ouro: objeto menor que o kernel → removido
        "abertura": lambda img: cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel,
                                                  iterations=iteracoes),

        # FECHAMENTO: dilatação seguida de erosão
        # Efeito: preenche buracos pequenos dentro dos objetos
        # Útil para: consertar letras quebradas (fontes finas, tinta fraca)
        "fechamento": lambda img: cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel,
                                                    iterations=iteracoes),

        # GRADIENTE MORFOLÓGICO: dilatação - erosão
        # Efeito: detecta bordas dos objetos
        # Útil para: encontrar contornos de letras
        "gradiente": lambda img: cv2.morphologyEx(img, cv2.MORPH_GRADIENT, kernel),

        # TOP HAT: imagem original - abertura
        # Efeito: isola objetos mais brilhantes que o fundo
        # Útil para: realçar texto em fundos não uniformes
        "tophat": lambda img: cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel),

        # BLACK HAT: fechamento - imagem original
        # Efeito: isola objetos mais escuros que o fundo
        # Útil para: realçar texto escuro em fundos com variações
        "blackhat": lambda img: cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, kernel),
    }

    if operacao not in operacoes_morfologicas:
        raise ValueError(f"Operação desconhecida: {operacao}")

    return operacoes_morfologicas[operacao](imagem_binaria)