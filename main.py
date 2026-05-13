from pathlib import Path

from application.use_cases.extrair_texto_de_imagem import \
    extrair_texto_de_imagem
from application.use_cases.extrair_texto_de_pdf import extrair_texto_de_pdf
from config.configuracao_ocr import ConfiguracaoOcr
from infrastructure.image.carregador_opencv import CarregadorOpenCV
from infrastructure.ocr.diagnóstico import comparar_thresholds_de_imagem
from infrastructure.ocr.motor_tesseract import (
    MotorTesseract, MotorTesseractComPreprocessamento)
from infrastructure.ocr.preprocessamento.pipeline import ConfiguracaoPipeline
from infrastructure.pdf.conversor_pymupdf import ConversorPymupdf

PASTA_DEBUG = Path(__file__).resolve().parent / "debug_pipeline"
CAMINHO_IMAGEM = Path(__file__).resolve().parent / "img" / "receita_1.jpg"
CAMINHO_PDF = Path(__file__).resolve().parent / "pdfs" / "receita_5.pdf"

def main() -> None:
    configuracao = ConfiguracaoOcr(
        caminho_tesseract=r"C:/Program Files/Tesseract-OCR/tesseract.exe",
    )

    motor_base = MotorTesseract.a_partir_da_configuracao(configuracao)
    motor = MotorTesseractComPreprocessamento(
        motor=motor_base,
        config=ConfiguracaoPipeline(salvar_intermediarios=True, pasta_debug="debug_pipeline"),
    )

    opcao = input(
        "1 → PDF   "
        "2 → Imagem   "
        "3 → Comparar thresholds (debug_pipeline/03_suavizada.png): "
    )

    if opcao == "1":
        resultados = extrair_texto_de_pdf(
            CAMINHO_PDF,
            conversor=ConversorPymupdf(),
            motor=motor,
        )
        for res in resultados:
            print(f"\n--- Origem: {res.caminho_origem} ---")
            print(res.texto)

    elif opcao == "2":
        resultado = extrair_texto_de_imagem(
            CAMINHO_IMAGEM,
            carregador=CarregadorOpenCV(),
            motor=motor,
        )
        print(f"\n--- Origem: {resultado.caminho_origem} ---")
        print(resultado.texto)

    elif opcao == "3":
        imagem_debug = PASTA_DEBUG / "03_suavizada.png"
        if not imagem_debug.is_file():
            print("Arquivo não encontrado. Rode a opção 1 ou 2 com salvar_intermediarios=True primeiro.")
        else:
            comparar_thresholds_de_imagem(imagem_debug)


if __name__ == "__main__":
    main()
