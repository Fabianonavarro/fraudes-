<div align="center">

# 💳 Detecção de Fraude em Cartão de Crédito (`fraudes-`)

Pipeline de Machine Learning **portátil** (Windows, Linux e macOS) com **ponto único de entrada** (`fraude.py`) unindo execução via **CLI** e painel interativo em **Streamlit** para avaliação de modelos (**Caso 1 — Modelo**) e escoragem de lotes (**Caso 2 — Futuro**).

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--Learn-1.4%2B-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-189AB4?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

</div>

---

## 📌 Visão Geral

Este projeto reúne dois fluxos em uma única base:

1. **Caso 1 — Modelo (Treino e Auditoria):** carrega a base de transações, cria `Amount_log`, treina e compara **Logistic Regression**, **Random Forest** e **XGBoost** usando **PR-AUC** e gera métricas por limiar (`precision`, `recall`, `f1`, `tp`, `fp`, `fn`, `tn`).
2. **Caso 2 — Futuro (Projeção e Alertas):** escora a tabela `amostra` (`inputs/amostra_teste.csv`) — ou um CSV enviado no upload do Streamlit — aplicando o limiar escolhido, exibindo a distribuição em `log10`, o ranking de risco e o painel comparativo **Atual vs. Projeção**.

---

## 🗂️ Estrutura do Repositório

```text
fraudes-/
├── modelo.py          # ⚙️ Motor: dados, features, treino, métricas e gráficos (Agg)
├── futuro.py          # 🚀 Escoragem em lote via CLI reutilizando o motor de modelo.py
├── fraude.py          # 🖥️ Entrada única: CLI + painel Streamlit (Modelo e Futuro)
├── fraude.bat         # 🪟 Atalho para abrir o Streamlit no Windows
├── requirements.txt   # 📦 Dependências portáteis
├── .gitignore         # 🚫 Bloqueia env/, creditcard.csv, inputs/*.csv e results/*
└── README.md          # 📖 Documentação completa
