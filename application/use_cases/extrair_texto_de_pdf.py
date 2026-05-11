from pathlib import Path
from typing import List

from domain.entities.resultado_extracao import ResultadoExtracao
from domain.ports.conversor_pdf import ConversorPdf
from domain.ports.motor_ocr import MotorOcr


def extrair_texto_de_pdf(
    caminho_pdf: Path,
    conversor: ConversorPdf,
    motor: MotorOcr,
) -> List[ResultadoExtracao]:
    """
    Caso de uso: converte um PDF em imagens e extrai o texto de cada página.
    """
    imagens = conversor.converter(caminho_pdf)
    
    resultados = []
    for i, imagem in enumerate(imagens):
        texto = motor.extrair_texto(imagem)
        # Criamos um identificador para a página (ex: arquivo.pdf [Página 1])
        origem = f"{caminho_pdf.name} [Página {i+1}]"
        resultados.append(ResultadoExtracao(texto=texto, caminho_origem=Path(origem)))
        
    return resultados
