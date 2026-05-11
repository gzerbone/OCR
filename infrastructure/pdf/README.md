# Infraestrutura PDF — conversão PDF → imagens

Esta pasta contém a implementação da porta [`domain/ports/conversor_pdf.py`](../../domain/ports/conversor_pdf.py): converter um arquivo PDF em uma **lista de imagens** (`list[numpy.ndarray]`), uma matriz por página, para o pipeline de OCR.

---

## Implementação atual: `conversor_pymupdf.py`

Classe **`ConversorPymupdf`**, usando o pacote **PyMuPDF** (importar como `fitz`).

- Abre o PDF com `fitz.open(caminho_pdf)` e itera as páginas.
- Para cada página, `get_pixmap(matrix=...)` renderiza a página em pixels.
- Os bytes do `Pixmap` viram `numpy.ndarray` com formato altura × largura × canais (`pix.n`, em geral 3 para RGB).

Parâmetro **`zoom`** (padrão `4.0`): define a matriz `fitz.Matrix(zoom, zoom)`. O PDF usa unidades de ponto (72 pt por polegada); ampliar a matriz aumenta a resolução da imagem gerada, o que costuma **melhorar o OCR** em documentos escaneados ou fotos de receitas — ao custo de mais memória e tempo.

### Licença

PyMuPDF é distribuído sob **AGPL**. Se o uso comercial não for compatível com AGPL, considere outra estratégia (por exemplo `pdf2image` + Poppler, respeitando a licença dessas peças).

---

## Outras bibliotecas (referência)

| Biblioteca   | Prós                                         | Contras                                      |
|-------------|-----------------------------------------------|----------------------------------------------|
| **PyMuPDF** | Sem Poppler extra, rápido, API rica          | AGPL; conversão é “renderizar” a página    |
| `pdf2image` | API simples, boa qualidade com Poppler       | Exige Poppler instalado no sistema           |
| `pdfplumber`| Ótimo para texto nativo no PDF               | Não substitui renderização para OCR de scan|

---

## Alternativa com `pdf2image` (esqueleto)

Útil se você já tiver Poppler no PATH e quiser DPI explícito em vez de `fitz.Matrix`:

```python
# infrastructure/pdf/conversor_pdf2image.py (exemplo — não incluído no repo por padrão)
from pathlib import Path
from typing import List

import numpy as np
from pdf2image import convert_from_path

from domain.ports.conversor_pdf import ConversorPdf


class ConversorPdf2Image(ConversorPdf):
    def __init__(self, dpi: int = 300) -> None:
        self._dpi = dpi

    def converter(self, caminho_pdf: Path) -> List[np.ndarray]:
        paginas_pil = convert_from_path(str(caminho_pdf), dpi=self._dpi)
        return [np.array(pagina) for pagina in paginas_pil]
```

Depois injete `ConversorPdf2Image()` no lugar de `ConversorPymupdf()` em `extrair_texto_de_pdf` / `main.py`.

---

## Integração no projeto

1. Caso de uso: [`application/use_cases/extrair_texto_de_pdf.py`](../../application/use_cases/extrair_texto_de_pdf.py) — chama `conversor.converter` e em seguida `motor.extrair_texto` em cada página.
2. Entrada de demonstração: [`main.py`](../../main.py) — opção `1` usa `ConversorPymupdf()` e `extrair_texto_de_pdf`.

---

## Dicas para PDFs de receitas (imagem)

- Aumente `zoom` se letras pequenas ou baixa nitidez piorarem o OCR.
- PDFs só com bitmap já são “imagem”; o que importa é **resolução efetiva** após o `get_pixmap`.
- Se aparecer erro de `reshape` por número de canais (CMYK, escala de cinza), trate `pix.n` ou converta o `Pixmap` para RGB antes de montar o `ndarray` (PyMuPDF permite `pixmap` em espaço de cor específico — consulte a documentação oficial do PyMuPDF para o seu caso).
