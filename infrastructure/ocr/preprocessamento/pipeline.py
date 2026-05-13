import os
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from domain.ports.motor_ocr import MotorOcr
from infrastructure.ocr.preprocessamento.binarizacao import aplicar_threshold
from infrastructure.ocr.preprocessamento.conversor import converter_para_cinza
from infrastructure.ocr.preprocessamento.filtros import aplicar_suavizacao
from infrastructure.ocr.preprocessamento.morfologia import aplicar_morfologia
from infrastructure.ocr.preprocessamento.redimensionamento import \
    redimensionar_para_ocr


@dataclass
class ConfiguracaoPipeline:
    """
    Configuração centralizada do pipeline de pré-processamento.
    Altere estes parâmetros para adaptar ao seu tipo de receita.
    """
    # Redimensionamento
    largura_minima: int = 2000          # redimensionar se menor que isso
    largura_alvo: int = 2480            # A4 em 300 DPI (~210mm × 300/25.4)

    # Suavização
    aplicar_blur: bool = True
    tipo_blur: str = "gaussiano"        # "gaussiano", "mediana", "bilateral"
    intensidade_blur: int = 3

    # Threshold
    tipo_threshold: str = "otsu"        # "otsu", "adaptativo_gaussiano"
    tamanho_bloco_adaptativo: int = 11
    constante_c: int = 2

    # Morfologia
    aplicar_morfologia: bool = True
    operacao_morfologica: str = "abertura"  # remove ruído
    tamanho_kernel_morfologico: int = 2

    # Tesseract
    idioma_tesseract: str = "por"       # português
    # --oem 3: usar o melhor motor disponível (LSTM)
    # --psm 6: assume bloco de texto uniforme (bom para receitas)
    # outras opções de psm:
    #   3 = automático (padrão)
    #   4 = coluna única de texto
    #   6 = bloco de texto uniforme
    #   11 = texto esparso
    configuracao_tesseract: str = "--oem 3 --psm 6"

    # Debug
    salvar_intermediarios: bool = False
    pasta_debug: str = "debug_pipeline"


def preprocessar_imagem(
    imagem: np.ndarray,
    config: ConfiguracaoPipeline,
) -> np.ndarray:
    """
    Executa somente as etapas de pré-processamento (sem OCR).

    Recebe um array BGR do OpenCV e retorna a imagem binarizada e limpa,
    pronta para ser passada ao motor de OCR.

    Etapas:
        1. Redimensionamento (se necessário)
        2. Conversão para escala de cinza
        3. Suavização / redução de ruído
        4. Binarização (threshold)
        5. Morfologia (limpeza final)
    """
    etapas = {}

    # --- ETAPA 1: REDIMENSIONAMENTO ---
    altura, largura = imagem.shape[:2]
    if largura < config.largura_minima:
        imagem_atual = redimensionar_para_ocr(imagem, config.largura_alvo)
        etapas["01_redimensionada"] = imagem_atual.copy()
        print(f"✅ [1/5] Redimensionado para {config.largura_alvo}px de largura")
    else:
        imagem_atual = imagem.copy()
        print(f"⏭️  [1/5] Redimensionamento não necessário ({largura}px)")

    # --- ETAPA 2: CONVERSÃO PARA CINZA ---
    imagem_cinza = converter_para_cinza(imagem_atual)
    etapas["02_cinza"] = imagem_cinza.copy()
    print(f"✅ [2/5] Convertido para escala de cinza")

    # --- ETAPA 3: SUAVIZAÇÃO (REDUÇÃO DE RUÍDO) ---
    if config.aplicar_blur:
        imagem_suave = aplicar_suavizacao(
            imagem_cinza,
            tipo=config.tipo_blur,
            intensidade=config.intensidade_blur,
        )
        etapas["03_suavizada"] = imagem_suave.copy()
        print(f"✅ [3/5] Blur {config.tipo_blur} aplicado (k={config.intensidade_blur})")
    else:
        imagem_suave = imagem_cinza
        print(f"⏭️  [3/5] Blur ignorado")

    # --- ETAPA 4: BINARIZAÇÃO ---
    imagem_binaria = aplicar_threshold(
        imagem_suave,
        tipo=config.tipo_threshold,
        tamanho_bloco=config.tamanho_bloco_adaptativo,
        constante_c=config.constante_c,
    )
    etapas["04_binaria"] = imagem_binaria.copy()
    print(f"✅ [4/5] Threshold '{config.tipo_threshold}' aplicado")

    # --- ETAPA 5: MORFOLOGIA (LIMPEZA FINAL) ---
    if config.aplicar_morfologia:
        imagem_limpa = aplicar_morfologia(
            imagem_binaria,
            operacao=config.operacao_morfologica,
            tamanho_kernel=config.tamanho_kernel_morfologico,
        )
        etapas["05_morfologia"] = imagem_limpa.copy()
        print(f"✅ [5/5] Morfologia '{config.operacao_morfologica}' aplicada")
    else:
        imagem_limpa = imagem_binaria
        print(f"⏭️  [5/5] Morfologia ignorada")

    if config.salvar_intermediarios:
        _salvar_etapas_debug(etapas, config.pasta_debug)

    return imagem_limpa


def executar_pipeline_ocr(
    caminho_imagem: str,
    motor: MotorOcr,
    config: Optional[ConfiguracaoPipeline] = None,
) -> dict:
    """
    Pipeline completo de pré-processamento e OCR para receitas médicas.

    Aceita o motor de OCR via injeção de dependência, respeitando o contrato
    definido em domain.ports.motor_ocr.

    Retorna:
        dict com:
            - texto: texto extraído
            - etapas: imagens intermediárias (se debug ativo)
    """
    if config is None:
        config = ConfiguracaoPipeline()

    # Carregamento via imdecode — cv2.imread quebra com acentos no caminho no Windows
    dados = np.fromfile(caminho_imagem, dtype=np.uint8)
    imagem_original = cv2.imdecode(dados, cv2.IMREAD_COLOR)
    if imagem_original is None:
        raise FileNotFoundError(
            f"Não foi possível carregar a imagem: {caminho_imagem}"
        )
    print(f"✅ Imagem carregada: {imagem_original.shape}")

    imagem_processada = preprocessar_imagem(imagem_original, config)

    texto_extraido = motor.extrair_texto(imagem_processada)

    print(f"\n{'='*50}")
    print(f"📝 TEXTO EXTRAÍDO:")
    print(f"{'='*50}")
    print(texto_extraido)

    return {
        "texto": texto_extraido,
        "etapas": {},
    }


def _salvar_etapas_debug(etapas: dict, pasta: str) -> None:
    """Salva cada etapa do pipeline para inspeção visual."""
    os.makedirs(pasta, exist_ok=True)
    for nome, imagem in etapas.items():
        caminho = os.path.join(pasta, f"{nome}.png")
        cv2.imwrite(caminho, imagem)
    print(f"\n🔍 {len(etapas)} etapas de debug salvas em: {pasta}/")
