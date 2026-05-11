# OCR — Extração de texto de imagens e PDFs

Projeto em camadas (domínio, aplicação, infraestrutura) para extrair texto de **imagens** (OpenCV + Tesseract) e de **PDFs** (PyMuPDF renderiza cada página; Tesseract faz o OCR). Pensado para fluxos como receitas escaneadas ou PDFs compostos por imagens.

---

## Estrutura do projeto

```
OCR/
├── main.py                          ← Entrada interativa (PDF ou imagem)
├── requirements.txt
├── .gitignore
│
├── domain/                          ← Regras e contratos (sem libs de infra)
│   ├── entities/
│   │   └── resultado_extracao.py
│   └── ports/
│       ├── carregador_imagem.py
│       ├── motor_ocr.py
│       └── conversor_pdf.py
│
├── application/
│   └── use_cases/
│       ├── extrair_texto_de_imagem.py
│       └── extrair_texto_de_pdf.py
│
├── infrastructure/
│   ├── image/
│   │   └── carregador_opencv.py
│   ├── ocr/
│   │   └── motor_tesseract.py
│   └── pdf/
│       ├── conversor_pymupdf.py     ← Implementação ConversorPdf (PyMuPDF)
│       └── README.md                ← Detalhes da conversão PDF → imagem
│
├── config/
│   └── configuracao_ocr.py          ← Idioma, caminho do Tesseract
│
├── tests/
│   └── test_extrair_texto_de_imagem.py
│
├── img/                             ← Exemplo: imagem de receita
└── pdfs/                            ← Exemplo: PDF de receita
```

**Regra de ouro em `domain/`:** não importar OpenCV, PyMuPDF, pytesseract, etc. Contratos (`ports`) e entidades apenas.

---

## Responsabilidade de cada camada

### `domain/`

Define **o quê** o sistema promete: `ResultadoExtracao`, `CarregadorImagem`, `MotorOcr`, `ConversorPdf`.

### `application/`

Orquestra **como** usar as portas:

- **Imagem:** `carregador.carregar(caminho)` → `motor.extrair_texto(imagem)` → um `ResultadoExtracao`.
- **PDF:** `conversor.converter(caminho_pdf)` → lista de `numpy.ndarray` (uma por página) → para cada uma, `motor.extrair_texto(imagem)` → lista de `ResultadoExtracao`.

Trocar o carregador de imagem ou o motor OCR é só injetar outra implementação da mesma porta.

### `infrastructure/`

Implementações concretas: OpenCV, Tesseract (pytesseract), PyMuPDF (`import fitz`).

### `config/`

Parâmetros centralizados (`ConfiguracaoOcr`: idioma, caminho do executável do Tesseract).

---

## Fluxo atual

### Imagem

```
main.py
  → ConfiguracaoOcr
  → CarregadorOpenCV + MotorTesseract
  → extrair_texto_de_imagem(caminho, carregador, motor)
        → ndarray → str → ResultadoExtracao
```

### PDF

```
main.py
  → ConfiguracaoOcr
  → ConversorPymupdf + MotorTesseract
  → extrair_texto_de_pdf(caminho_pdf, conversor, motor)
        → [ndarray, ...] → para cada página: str → ResultadoExtracao
```

Cada item da lista de PDF corresponde a **uma página**; `caminho_origem` indica arquivo e número da página (ex.: `receita_2.pdf [Página 1]`).

---

## Instalação

### Python

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/macOS

pip install -r requirements.txt
```

O arquivo inclui **PyMuPDF** (`pymupdf`) para a conversão de PDF.

### Tesseract (obrigatório para OCR)

- **Windows:** [instalador UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki)
- **Linux (Debian/Ubuntu):** `sudo apt install tesseract-ocr tesseract-ocr-por`

Ajuste o caminho do executável em `main.py` (`ConfiguracaoOcr.caminho_tesseract`) ou estenda a config para ler de variável de ambiente.

---

## Como executar

Os caminhos padrão estão em `main.py` (`CAMINHO_PDF`, `CAMINHO_IMAGEM`). Coloque seus arquivos em `pdfs/` e `img/` ou altere essas constantes.

```bash
python main.py
```

- Digite **1** para processar o PDF configurado (uma saída por página).
- Digite **2** para processar a imagem configurada.

---

## Testes

```bash
pytest tests/
```

---

## Serialização JSON (opcional)

`ResultadoExtracao` é um `dataclass`:

```python
import json
from dataclasses import asdict

resultado = extrair_texto_de_imagem(...)
print(json.dumps(asdict(resultado), default=str, ensure_ascii=False, indent=2))
```

Para PDF, itere a lista retornada por `extrair_texto_de_pdf` e serialize cada item.

---

## PDF: opções e licença

A implementação atual usa **PyMuPDF** (`fitz`). A licença é **AGPL**; avalie o uso em produto comercial. Alternativas e detalhes técnicos: [infrastructure/pdf/README.md](infrastructure/pdf/README.md).

---

## Próximos passos sugeridos

- Expor configuração (caminhos, idioma, zoom do PDF) via `.env` ou CLI.
- API HTTP (FastAPI/Flask) chamando os mesmos casos de uso.
- Preencher `metadados` em `ResultadoExtracao` (confiança, tempo, etc.).

---

## Dependências entre camadas

```
  main.py
      │
      ▼
 application/     →  domain/
      │                  ▲
      │                  │ implementa
      ▼                  │
 infrastructure/  →  domain/
                      config/
```

`domain/` não depende das outras pastas; as dependências apontam para dentro.
