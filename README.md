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

🚫 O Que NÃO Sobe para o GitHub (e Por Quê)Por questões de espaço, segurança e portabilidade, o .gitignore bloqueia:Item bloqueadoPor que não sobeComo surge na máquina de quem usarenv/ (e .venv/, venv/)Pesado, específico do SO e quebra em outras máquinasCriado localmente com python -m venv env + pip install -r requirements.txtcreditcard.csvArquivo grande (~151 MB)Baixado automaticamente pelo modelo.py do link público do TensorFlow na 1ª execuçãoinputs/*.csvAmostras locais geradas durante testesGerado automaticamente em inputs/amostra_teste.csv ou enviado via uploadresults/*Artefatos pesados/dinâmicos (.joblib, .json, .csv, .png)Gerados localmente ao treinar/escorar (modelo_fraude.joblib, teste_base.json, previsoes_futuras.csv, atual_vs_projecao.png)__pycache__/, *.pycCache temporário de bytecodeRecriado automaticamente pelo Python🔍 Explicação de Cada Arquivomodelo.py: carrega o dataset (local primeiro, com fallback para https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv), calcula Amount_log com clip(lower=0), monta os pipelines (log_reg, rf, xgb), avalia limiares e gera as figuras com backend Agg.futuro.py: escora CSVs via CLI usando um .joblib já treinado, salva results/previsoes_futuras.csv e atualiza results/atual_vs_projecao.png.fraude.py: detecta automaticamente se está em CLI ou Streamlit. No navegador, exibe KPIs, gráfico lado a lado, abas Caso 1 — Modelo e Caso 2 — Futuro, slider de limiar, upload de CSV e download das previsões.fraude.bat: script de atalho do Windows que entra na pasta do projeto e tenta rodar env\Scripts\python.exe -m streamlit run fraude.py (com fallback para python).requirements.txt: lista enxuta de dependências multiplataforma.🍴 Passo a Passo: Como Fazer Fork, Acessar, Instalar e Rodar1. Fork e Acesso ao RepositórioAcesse https://github.com/Fabianonavarro/fraudes-.Clique em Fork no topo da página para criar uma cópia na sua conta GitHub.Clone o seu fork (ou o repositório original) no terminal:

git clone [https://github.com/](https://github.com/)<SEU_USUARIO>/fraudes-.git
cd fraudes-

2. Criar o Ambiente Virtual (env) e Instalar Dependências
Importante: como a pasta env/ não vem no GitHub, você precisa criá-la e instalar os pacotes antes de rodar o fraude.bat ou o Streamlit — senão ocorre No module named streamlit.

Windows (PowerShell):

python -m venv env
.\env\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

Windows (CMD):

DOS
python -m venv env
env\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Linux / macOS:

Bash
python3 -m venv env
source env/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
3. Como Rodar o fraude.bat (Windows)
Confirme que o env já foi criado e que o requirements.txt foi instalado dentro dele.

Execute o atalho a partir da raiz do projeto:

No PowerShell:

PowerShell
.\fraude.bat
No CMD:

DOS
fraude.bat
Pelo Explorador de Arquivos: dê duplo clique em fraude.bat.

O script abre o painel em http://localhost:8501 com env\Scripts\python.exe -m streamlit run fraude.py.

4. Rodar Streamlit Direto (Qualquer Sistema)
Bash
python -m streamlit run fraude.py
5. Rodar via CLI (Sem Abrir Navegador)
Bash
python fraude.py --limiar 0.60
python fraude.py --retrain --limiar 0.60
python futuro.py --entrada inputs/amostra_teste.csv --limiar 0.60
🛠️ Solução Rápida de Problemas
Problema	Causa comum	Solução
No module named streamlit ao rodar fraude.bat	O env existe, mas está sem dependências	Ative o env e rode python -m pip install -r requirements.txt
Falha ao baixar creditcard.csv	Sem internet ou bloqueio de rede	Baixe manualmente de https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv e salve como creditcard.csv na raiz
Arquivo de entrada não encontrado	Primeira execução sem amostra gerada	Rode python fraude.py uma vez ou informe --entrada caminho/arquivo.csv

### Como publicar essa atualização no `fraudes-`
```cmd
cd /d C:\Projetos\Python\fraude
git status
git add README.md
git commit -m "docs: detalha itens fora do git, uso do fraude.bat e fluxo de fork"
git push
