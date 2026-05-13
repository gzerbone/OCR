from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from infrastructure.ocr.preprocessamento.binarizacao import aplicar_threshold


def _carregar_bgr(caminho: Path) -> np.ndarray | None:
    """
    Carrega BGR via imdecode — no Windows, cv2.imread quebra com acentos no caminho
    (mesma estratégia que infrastructure/image/carregador_opencv.py).
    """
    dados = np.fromfile(caminho, dtype=np.uint8)
    return cv2.imdecode(dados, cv2.IMREAD_COLOR)


def inspecionar_imagem(caminho_imagem: str | Path) -> None:
    """
    Função diagnóstica: a primeira coisa que você SEMPRE deve fazer
    ao receber uma imagem para OCR. Conhecer a imagem antes de tocá-la.
    """

    # --- CARREGAMENTO ---
    # cv2.IMREAD_COLOR = carrega em BGR com 3 canais (padrão)
    # cv2.IMREAD_GRAYSCALE = carrega já em escala de cinza
    # cv2.IMREAD_UNCHANGED = mantém canal alpha se existir (PNG transparente)
    caminho_resolvido = Path(caminho_imagem).resolve()
    if not caminho_resolvido.is_file():
        raise FileNotFoundError(f"Arquivo de imagem inexistente: {caminho_resolvido}")

    imagem_colorida = _carregar_bgr(caminho_resolvido)

    # imdecode retorna None se os bytes não forem uma imagem válida
    if imagem_colorida is None:
        raise ValueError(f"Não foi possível decodificar a imagem (formato inválido?): {caminho_resolvido}")

    # --- INSPEÇÃO BÁSICA ---
    # .shape retorna uma tupla: (altura, largura) ou (altura, largura, canais)
    altura, largura, canais = imagem_colorida.shape

    # .dtype indica o tipo de dado — quase sempre uint8 para imagens
    # uint8 = inteiro sem sinal de 8 bits = valores de 0 a 255
    tipo_dado = imagem_colorida.dtype

    # Número total de pixels
    total_pixels = altura * largura

    print("=" * 50)
    print("📊 DIAGNÓSTICO DA IMAGEM")
    print("=" * 50)
    print(f"📐 Dimensões:      {largura} x {altura} pixels")
    print(f"🎨 Canais:         {canais} (BGR)")
    print(f"💾 Tipo de dado:   {tipo_dado}")
    print(f"🔢 Total pixels:   {total_pixels:,}")
    print(f"📦 Shape completo: {imagem_colorida.shape}")

    # --- ANÁLISE DE INTENSIDADE ---
    # Convertemos para cinza para analisar o brilho geral
    imagem_cinza = cv2.cvtColor(imagem_colorida, cv2.COLOR_BGR2GRAY)

    # Estatísticas dos valores de pixel
    valor_minimo = imagem_cinza.min()   # pixel mais escuro
    valor_maximo = imagem_cinza.max()   # pixel mais claro
    valor_medio  = imagem_cinza.mean()  # brilho médio
    desvio_pad   = imagem_cinza.std()   # quanto os valores variam

    print(f"\n🌓 ANÁLISE DE BRILHO (escala de cinza)")
    print(f"   Mínimo (mais escuro): {valor_minimo}")
    print(f"   Máximo (mais claro):  {valor_maximo}")
    print(f"   Média de brilho:      {valor_medio:.1f}")
    print(f"   Desvio padrão:        {desvio_pad:.1f}")

    # --- DIAGNÓSTICO AUTOMÁTICO ---
    # Aqui começamos a PENSAR como engenheiros de visão
    print(f"\n🔍 DIAGNÓSTICO AUTOMÁTICO")

    # Imagem muito escura: média baixa indica subexposição
    if valor_medio < 80:
        print("   ⚠️  Imagem MUITO ESCURA — pode precisar de aumento de brilho")

    # Imagem muito clara: média alta indica superexposição
    elif valor_medio > 200:
        print("   ⚠️  Imagem MUITO CLARA — pode estar lavada/superexposta")

    else:
        print("   ✅ Brilho médio aparentemente adequado")

    # Baixo contraste: desvio padrão pequeno significa
    # que os pixels estão todos com valores parecidos (imagem "apagada")
    if desvio_pad < 30:
        print("   ⚠️  BAIXO CONTRASTE — texto pode se confundir com fundo")
    else:
        print("   ✅ Contraste aparentemente razoável")

    # Resolução baixa impacta diretamente o Tesseract
    if largura < 1000 or altura < 1000:
        print("   ⚠️  RESOLUÇÃO BAIXA — considere redimensionar (mínimo recomendado: 300 DPI)")
    else:
        print("   ✅ Resolução aparentemente adequada para OCR")

    # --- VISUALIZAÇÃO ---
    _visualizar_diagnostico(imagem_colorida, imagem_cinza)


def _visualizar_diagnostico(
    imagem_colorida: np.ndarray,
    imagem_cinza: np.ndarray
) -> None:
    """
    Visualiza a imagem e seu histograma lado a lado.
    O histograma é a 'impressão digital' da imagem — revela muito sobre ela.
    """

    figura, eixos = plt.subplots(1, 3, figsize=(15, 5))
    figura.suptitle("Diagnóstico Visual da Imagem", fontsize=14, fontweight='bold')

    # Painel 1: imagem colorida original
    # OpenCV usa BGR, matplotlib usa RGB — precisamos converter para exibir corretamente
    imagem_rgb = cv2.cvtColor(imagem_colorida, cv2.COLOR_BGR2RGB)
    eixos[0].imshow(imagem_rgb)
    eixos[0].set_title("Imagem Original (RGB)")
    eixos[0].axis('off')  # esconde os eixos numéricos

    # Painel 2: imagem em escala de cinza
    # cmap='gray' diz ao matplotlib para usar escala de cinza (senão colore estranhamente)
    eixos[1].imshow(imagem_cinza, cmap='gray')
    eixos[1].set_title("Escala de Cinza")
    eixos[1].axis('off')

    # Painel 3: histograma de intensidades
    # O histograma conta quantos pixels existem para cada valor de 0 a 255
    # - Pico à esquerda (próximo ao 0) = imagem escura
    # - Pico à direita (próximo ao 255) = imagem clara
    # - Distribuição espalhada = bom contraste
    # - Distribuição concentrada = baixo contraste
    eixos[2].hist(
        imagem_cinza.ravel(),  # .ravel() transforma a matriz 2D em vetor 1D
        bins=256,              # 256 barras, uma por valor possível (0-255)
        range=(0, 256),        # intervalo dos valores
        color='gray',
        alpha=0.7
    )
    
    eixos[2].set_title("Histograma de Intensidades")
    eixos[2].set_xlabel("Valor do pixel (0=preto, 255=branco)")
    eixos[2].set_ylabel("Quantidade de pixels")
    eixos[2].axvline(x=imagem_cinza.mean(), color='red',
                     linestyle='--', label=f'Média: {imagem_cinza.mean():.0f}')
    eixos[2].legend()

    plt.tight_layout()
    plt.savefig("diagnostico_imagem.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("\n💾 Diagnóstico salvo em: diagnostico_imagem.png")


def comparar_thresholds(imagem_cinza: np.ndarray) -> None:
    """
    Compara todos os métodos de threshold na mesma imagem.
    Essencial para escolher o melhor para sua receita médica.
    """

    resultados = {
        "Simples (T=127)":       aplicar_threshold(imagem_cinza, "simples", 127),
        "Simples (T=180)":       aplicar_threshold(imagem_cinza, "simples", 180),
        "Otsu":                  aplicar_threshold(imagem_cinza, "otsu"),
        "Adaptativo Gaussiano\n(bloco=11, C=2)":
                                 aplicar_threshold(imagem_cinza, "adaptativo_gaussiano", 128, 11, 2),
        "Adaptativo Gaussiano\n(bloco=25, C=5)":
                                 aplicar_threshold(imagem_cinza, "adaptativo_gaussiano", 128, 25, 5),
    }

    figura, eixos = plt.subplots(2, 3, figsize=(18, 10))
    eixos = eixos.ravel()  # transforma array 2D de eixos em 1D para facilitar

    # Original
    eixos[0].imshow(imagem_cinza, cmap='gray')
    eixos[0].set_title("Original (cinza)")
    eixos[0].axis('off')

    # Cada método de threshold
    for idx, (titulo, imagem_bin) in enumerate(resultados.items(), start=1):
        eixos[idx].imshow(imagem_bin, cmap='gray')
        eixos[idx].set_title(titulo, fontsize=9)
        eixos[idx].axis('off')

    plt.suptitle("Comparação de Métodos de Threshold", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig("comparacao_threshold.png", dpi=150)
    plt.show()
    print("💾 Comparação salva em: comparacao_threshold.png")


def comparar_thresholds_de_imagem(caminho_imagem: str | Path) -> None:
    """
    Carrega uma imagem do disco e abre a grade de comparação de thresholds.

    Útil quando você já sabe o caminho do arquivo e quer só a visualização
    (sem passar um array em escala de cinza manualmente).
    """
    caminho_resolvido = Path(caminho_imagem).resolve()
    if not caminho_resolvido.is_file():
        raise FileNotFoundError(f"Arquivo de imagem inexistente: {caminho_resolvido}")

    imagem_colorida = _carregar_bgr(caminho_resolvido)
    if imagem_colorida is None:
        raise ValueError(
            f"Não foi possível decodificar a imagem (formato inválido?): {caminho_resolvido}"
        )

    imagem_cinza = cv2.cvtColor(imagem_colorida, cv2.COLOR_BGR2GRAY)
    comparar_thresholds(imagem_cinza)


# Raiz do repositório: infrastructure/ocr/ -> sobe dois níveis -> img/receita_1.jpg
def _caminho_imagem_exemplo() -> Path:
    return Path(__file__).resolve().parent.parent.parent / "img" / "receita_1.jpg"


if __name__ == "__main__":
    _caminho = _caminho_imagem_exemplo()
    inspecionar_imagem(_caminho)
    comparar_thresholds_de_imagem(_caminho)
