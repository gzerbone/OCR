from pathlib import Path

from application.use_cases.extrair_texto_de_imagem import extrair_texto_de_imagem
from config.configuracao_ocr import ConfiguracaoOcr
from infrastructure.image.carregador_opencv import CarregadorOpenCV
from infrastructure.pdf.conversor_pymupdf import ConversorPymupdf
from infrastructure.ocr.motor_tesseract import MotorTesseract
from application.use_cases.extrair_texto_de_pdf import extrair_texto_de_pdf

CAMINHO_IMAGEM = Path(__file__).resolve().parent / "img" / "receita_2.jpg"
CAMINHO_PDF = Path(__file__).resolve().parent / "pdfs" / "receita_2.pdf"

def main() -> None:
    configuracao = ConfiguracaoOcr(
        caminho_tesseract=r"C:/Program Files/Tesseract-OCR/tesseract.exe",
    )
    
    pdf_ou_img = input("Digite 1 para converter um PDF ou 2 para converter uma imagem: ")
    if pdf_ou_img == "1":
        resultados = extrair_texto_de_pdf(
            CAMINHO_PDF,
            conversor=ConversorPymupdf(),
            motor=MotorTesseract.a_partir_da_configuracao(configuracao),
        )
        for res in resultados:
            print(f"\n--- Origem: {res.caminho_origem} ---")
            print(res.texto)
    else:
        resultado = extrair_texto_de_imagem(
            CAMINHO_IMAGEM,
            carregador=CarregadorOpenCV(),
            motor=MotorTesseract.a_partir_da_configuracao(configuracao),
        )
        print(f"\n--- Origem: {resultado.caminho_origem} ---")
        print(resultado.texto)


if __name__ == "__main__":
    main()
