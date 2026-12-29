# Detecção de Fraude em Cartão de Crédito

Pipeline de Machine Learning portátil com entrada única em `fraude.py` (CLI + Streamlit) e motor em `modelo.py`.

## Arquivos principais
- `modelo.py`: dados, `Amount_log`, treino, métricas e gráficos.
- `futuro.py`: escoragem em lote via CLI.
- `fraude.py`: CLI e painel Streamlit (Caso 1 — Modelo / Caso 2 — Futuro).
- `fraude.bat`: atalho para Windows.

## Fork, instalação e execução
```bash
git clone https://github.com/Fabianonavarro/fraudes-.git
cd fraudes-
python -m venv env
# Windows: .\env\Scripts\Activate.ps1
# Linux/macOS: source env/bin/activate
pip install -r requirements.txt
python -m streamlit run fraude.py
```

## Base de dados
O arquivo `creditcard.csv` fica fora do Git via `.gitignore`. Se não existir localmente, o `modelo.py` baixa de [https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv).
