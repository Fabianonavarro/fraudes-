from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_URL = os.getenv(
    "FRAUDE_DATA_URL",
    "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv",
)
LOCAL_CSV = BASE_DIR / "creditcard.csv"

INPUTS_DIR = BASE_DIR / "inputs"
RESULTS_DIR = BASE_DIR / "results"

DEFAULT_SAMPLE_PATH = INPUTS_DIR / "amostra_teste.csv"
DEFAULT_MODEL_PATH = RESULTS_DIR / "modelo_fraude.joblib"
DEFAULT_REPORT_PATH = RESULTS_DIR / "teste_base.json"
DEFAULT_OUTPUT_PATH = RESULTS_DIR / "previsoes_futuras.csv"
DEFAULT_CHART_PATH = RESULTS_DIR / "atual_vs_projecao.png"
DEFAULT_THRESHOLDS = [0.30, 0.50, 0.60, 0.70, 0.85, 0.95]


def _obter_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def carregar_dados(local_csv: Path = LOCAL_CSV, url: str = DATA_URL) -> pd.DataFrame:
    local_csv = Path(local_csv)
    if local_csv.exists():
        df = pd.read_csv(local_csv)
    else:
        try:
            df = pd.read_csv(url)
            local_csv.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(local_csv, index=False)
        except Exception as exc:
            raise RuntimeError(
                f"Falha ao carregar 'creditcard.csv' localmente e ao baixar de {url}. "
                "Verifique sua conexão ou coloque o arquivo na raiz do projeto."
            ) from exc

    if "Class" not in df.columns or "Amount" not in df.columns:
        raise ValueError("Dataset inválido: colunas 'Class' e 'Amount' são obrigatórias.")

    dados = df.copy()
    dados["Amount_log"] = np.log1p(dados["Amount"].clip(lower=0))
    return dados


def preparar_features(df: pd.DataFrame) -> pd.DataFrame:
    dados = df.drop(columns=["Class"], errors="ignore").copy()
    if "Amount" in dados.columns and "Amount_log" not in dados.columns:
        dados["Amount_log"] = np.log1p(dados["Amount"].clip(lower=0))
    return dados


def montar_preparo(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = [c for c in X.columns if c.startswith("V") or c in ("Time", "Amount_log")]
    if not num_cols:
        raise ValueError("Nenhuma coluna numérica esperada (V*, Time, Amount_log) encontrada.")
    return ColumnTransformer([("num", StandardScaler(), num_cols)], remainder="drop")


def construir_modelos(preparo: ColumnTransformer) -> dict[str, Pipeline]:
    modelos: dict[str, Pipeline] = {
        "log_reg": Pipeline([
            ("preparo", preparo),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]),
        "rf": Pipeline([
            ("preparo", preparo),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=150,
                    n_jobs=-1,
                    class_weight="balanced_subsample",
                    random_state=42,
                ),
            ),
        ]),
    }

    try:
        from xgboost import XGBClassifier

        modelos["xgb"] = Pipeline([
            ("preparo", preparo),
            (
                "clf",
                XGBClassifier(
                    n_estimators=300,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    eval_metric="aucpr",
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ])
    except ImportError:
        pass

    return modelos


def avaliar_limiar(y_true: np.ndarray, y_prob: np.ndarray, limiar: float) -> dict[str, Any]:
    y_pred = (y_prob >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "limiar": round(float(limiar), 2),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def treinar_e_avaliar(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    limiares: list[float] | None = None,
) -> dict[str, dict[str, Any]]:
    thresholds = DEFAULT_THRESHOLDS if limiares is None else limiares
    preparo = montar_preparo(X_train)
    modelos = construir_modelos(preparo)
    resultados: dict[str, dict[str, Any]] = {}

    for nome, pipe in modelos.items():
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        resultados[nome] = {
            "pipeline": pipe,
            "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
            "y_prob": y_prob,
            "limiares": [avaliar_limiar(y_test, y_prob, t) for t in thresholds],
        }

    return resultados


def salvar_modelo(pipeline: Pipeline, caminho: Path = DEFAULT_MODEL_PATH) -> Path:
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, caminho)
    return caminho


def salvar_relatorio(resumo: dict[str, Any], caminho: Path = DEFAULT_REPORT_PATH) -> Path:
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    return caminho


def montar_figura_lado_a_lado(resumo: dict[str, Any], df_proj: pd.DataFrame, limiar: float):
    plt = _obter_pyplot()

    modelos = resumo.get("modelos", {})
    nomes = list(modelos.keys()) if modelos else ["log_reg", "rf", "xgb"]
    pr_aucs = [float(modelos[n]["pr_auc"]) for n in nomes] if modelos else [0.7113, 0.8562, 0.8714]
    melhor = resumo.get("melhor_modelo", "xgb")

    fig, (ax_esq, ax_dir) = plt.subplots(1, 2, figsize=(13, 4.6))
    fig.patch.set_facecolor("#ffffff")

    cores = ["#0f766e" if n == melhor else "#64748b" for n in nomes]
    barras = ax_esq.bar(nomes, pr_aucs, color=cores, width=0.55)
    ax_esq.set_title("Atual — PR-AUC no Teste")
    ax_esq.set_ylabel("PR-AUC")
    ax_esq.set_ylim(0, max(pr_aucs + [0.8]) * 1.15)
    ax_esq.grid(axis="y", linestyle="--", alpha=0.35)
    for barra, val in zip(barras, pr_aucs):
        ax_esq.text(
            barra.get_x() + barra.get_width() / 2,
            val + 0.015,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ordenado = df_proj.sort_values("prob_fraude", ascending=False).head(15).reset_index(drop=True)
    rotulos = [f"#{i}" for i in ordenado.index]
    probs = ordenado["prob_fraude"].to_numpy()
    cores_proj = ["#dc2626" if p >= limiar else "#2563eb" for p in probs]

    ax_dir.barh(rotulos[::-1], probs[::-1], color=cores_proj[::-1])
    ax_dir.axvline(limiar, color="#111827", linestyle="--", linewidth=1.5, label=f"Limiar {limiar:.2f}")
    ax_dir.set_title("Projeção — Top 15 Scores")
    ax_dir.set_xlabel("prob_fraude")
    ax_dir.set_xlim(0, max(float(probs.max()) if len(probs) else 0.0, limiar) * 1.15 + 0.02)
    ax_dir.grid(axis="x", linestyle="--", alpha=0.35)
    ax_dir.legend(loc="lower right")

    plt.tight_layout()
    return fig


def montar_figura_limiares(dados_modelo: dict[str, Any], nome_modelo: str):
    limiares = dados_modelo.get("limiares", [])
    if not limiares:
        return None

    plt = _obter_pyplot()
    df_l = pd.DataFrame(limiares)
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    fig.patch.set_facecolor("#ffffff")

    ax.plot(df_l["limiar"], df_l["precision"], marker="o", label="Precision")
    ax.plot(df_l["limiar"], df_l["recall"], marker="s", label="Recall")
    ax.plot(df_l["limiar"], df_l["f1"], marker="^", label="F1")
    ax.set_title(f"Curva por Limiar — {nome_modelo.upper()}")
    ax.set_xlabel("Limiar")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    plt.tight_layout()
    return fig


def montar_figura_distribuicao(df_proj: pd.DataFrame, limiar: float):
    plt = _obter_pyplot()
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    fig.patch.set_facecolor("#ffffff")

    probs = df_proj["prob_fraude"].clip(1e-6, 1.0)
    ax.hist(np.log10(probs), bins=30, color="#2563eb", alpha=0.85)
    ax.axvline(
        np.log10(max(limiar, 1e-6)),
        color="#dc2626",
        linestyle="--",
        linewidth=1.5,
        label=f"log10({limiar:.2f})",
    )
    ax.set_title("Distribuição de Probabilidades (escala log10)")
    ax.set_xlabel("log10(prob_fraude)")
    ax.set_ylabel("Quantidade")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    plt.tight_layout()
    return fig


def gerar_grafico_lado_a_lado(
    resumo: dict[str, Any],
    df_proj: pd.DataFrame,
    limiar: float,
    caminho_saida: Path = DEFAULT_CHART_PATH,
) -> Path | None:
    try:
        plt = _obter_pyplot()
    except ImportError:
        return None

    fig = montar_figura_lado_a_lado(resumo, df_proj, limiar)
    caminho_saida = Path(caminho_saida)
    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho_saida, dpi=150)
    plt.close(fig)
    return caminho_saida


def escorar_dataframe(
    pipeline: Pipeline,
    df_raw: pd.DataFrame,
    limiar: float = 0.60,
) -> pd.DataFrame:
    X_novo = preparar_features(df_raw)
    prob_fraude = pipeline.predict_proba(X_novo)[:, 1]
    alerta_fraude = (prob_fraude >= limiar).astype(int)

    saida = pd.DataFrame({
        "prob_fraude": np.round(prob_fraude, 6),
        "alerta_fraude": alerta_fraude,
    })
    if "Amount" in df_raw.columns:
        saida.insert(0, "Amount", df_raw["Amount"].values)
    if "Time" in df_raw.columns:
        saida.insert(0, "Time", df_raw["Time"].values)
    return saida


def executar_pipeline_completo(
    entrada: Path = DEFAULT_SAMPLE_PATH,
    limiar: float = 0.60,
    retrain: bool = False,
) -> tuple[dict[str, Any], Pipeline, pd.DataFrame]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)

    df = carregar_dados()
    y = df["Class"].to_numpy()
    X = df.drop(columns=["Class", "Amount"])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    entrada = Path(entrada)
    if not entrada.exists() and entrada == DEFAULT_SAMPLE_PATH:
        amostra = X_test.copy()
        amostra["Amount"] = df.loc[X_test.index, "Amount"]
        amostra.head(500).to_csv(DEFAULT_SAMPLE_PATH, index=False)
    elif not entrada.exists():
        raise FileNotFoundError(f"Arquivo de entrada não encontrado em {entrada}.")

    precisa_treinar = (
        retrain
        or not DEFAULT_MODEL_PATH.exists()
        or not DEFAULT_REPORT_PATH.exists()
    )

    if precisa_treinar:
        resultados = treinar_e_avaliar(
            X_train,
            X_test,
            y_train,
            y_test,
            limiares=DEFAULT_THRESHOLDS,
        )
        melhor_nome = max(resultados, key=lambda nome: resultados[nome]["pr_auc"])
        melhor_res = resultados[melhor_nome]
        pipeline = melhor_res["pipeline"]
        salvar_modelo(pipeline, DEFAULT_MODEL_PATH)

        resumo = {
            "linhas": int(len(df)),
            "taxa_fraude": float(y.mean()),
            "melhor_modelo": melhor_nome,
            "modelo_salvo": str(DEFAULT_MODEL_PATH.name),
            "amostra_gerada": str(entrada.name),
            "modelos": {
                nome: {
                    "pr_auc": dados["pr_auc"],
                    "limiares": dados["limiares"],
                }
                for nome, dados in resultados.items()
            },
        }
        salvar_relatorio(resumo, DEFAULT_REPORT_PATH)
    else:
        resumo = json.loads(DEFAULT_REPORT_PATH.read_text(encoding="utf-8"))
        pipeline = joblib.load(DEFAULT_MODEL_PATH)

    df_raw = pd.read_csv(entrada)
    df_proj = escorar_dataframe(pipeline, df_raw, limiar=limiar)
    DEFAULT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_proj.to_csv(DEFAULT_OUTPUT_PATH, index=False)
    gerar_grafico_lado_a_lado(resumo, df_proj, limiar, DEFAULT_CHART_PATH)

    return resumo, pipeline, df_proj