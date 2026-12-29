from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from modelo import (
    DEFAULT_CHART_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_OUTPUT_PATH,
    DEFAULT_REPORT_PATH,
    DEFAULT_SAMPLE_PATH,
    escorar_dataframe,
    executar_pipeline_completo,
    gerar_grafico_lado_a_lado,
    montar_figura_distribuicao,
    montar_figura_lado_a_lado,
    montar_figura_limiares,
)


def rodando_no_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


def rodar_cli() -> None:
    limiar = 0.60
    if "--limiar" in sys.argv:
        idx = sys.argv.index("--limiar")
        if idx + 1 < len(sys.argv):
            limiar = float(sys.argv[idx + 1])

    entrada = DEFAULT_SAMPLE_PATH
    if "--entrada" in sys.argv:
        idx = sys.argv.index("--entrada")
        if idx + 1 < len(sys.argv):
            entrada = Path(sys.argv[idx + 1])

    retrain = "--retrain" in sys.argv or not DEFAULT_MODEL_PATH.exists()
    resumo, _, df_proj = executar_pipeline_completo(
        entrada=entrada,
        limiar=limiar,
        retrain=retrain,
    )

    melhor = resumo["melhor_modelo"]
    pr_melhor = resumo["modelos"][melhor]["pr_auc"]
    alertas = int(df_proj["alerta_fraude"].sum())

    print(
        f"Linhas: {resumo['linhas']} | Taxa fraude: {resumo['taxa_fraude']:.4%} | "
        f"Campeão: {melhor} (PR-AUC={pr_melhor:.4f})"
    )
    for nome, dados in resumo["modelos"].items():
        print(f"  - {nome}: PR-AUC={dados['pr_auc']:.4f}")
    print(f"Projeção: {len(df_proj)} linhas | {alertas} alertas (limiar={limiar:.2f}) -> {DEFAULT_OUTPUT_PATH}")
    print(f"Gráfico: {DEFAULT_CHART_PATH}")


def rodar_streamlit() -> None:
    import streamlit as st

    st.set_page_config(page_title="Fraude — Modelo e Futuro", layout="wide")
    st.title("Fraude — Execução Completa (Modelo e Futuro)")

    with st.sidebar:
        st.header("Controles")
        caso = st.radio("Caso ativo", ["Modelo", "Futuro"])
        limiar = st.slider(
            "Limiar de alerta",
            min_value=0.10,
            max_value=0.95,
            value=0.60,
            step=0.05,
        )
        arquivo_upload = st.file_uploader("CSV para Futuro (opcional)", type=["csv"])
        forcar_treino = st.button("Retreinar modelos agora")
        salvar_csv = st.checkbox("Salvar previsoes_futuras.csv", value=True)
        salvar_png = st.checkbox("Atualizar atual_vs_projecao.png", value=True)

    resumo, pipeline, df_proj_base = executar_pipeline_completo(
        entrada=DEFAULT_SAMPLE_PATH,
        limiar=limiar,
        retrain=forcar_treino,
    )

    if arquivo_upload is not None:
        df_raw = pd.read_csv(arquivo_upload)
        origem = arquivo_upload.name
        df_proj = escorar_dataframe(pipeline, df_raw, limiar=limiar)
    else:
        origem = str(DEFAULT_SAMPLE_PATH)
        df_proj = df_proj_base.copy()
        df_proj["alerta_fraude"] = (df_proj["prob_fraude"] >= limiar).astype(int)

    if salvar_csv:
        DEFAULT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        df_proj.to_csv(DEFAULT_OUTPUT_PATH, index=False)

    if salvar_png:
        gerar_grafico_lado_a_lado(resumo, df_proj, limiar, DEFAULT_CHART_PATH)

    melhor = resumo.get("melhor_modelo", "xgb")
    modelos_dict = resumo.get("modelos", {})
    pr_melhor = modelos_dict.get(melhor, {}).get("pr_auc", 0.0)
    alertas = int(df_proj["alerta_fraude"].sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Campeão", str(melhor).upper())
    c2.metric("PR-AUC (teste)", f"{pr_melhor:.4f}")
    c3.metric("Linhas escoradas", f"{len(df_proj)}")
    c4.metric(f"Alertas (>= {limiar:.2f})", f"{alertas}")

    fig_side = montar_figura_lado_a_lado(resumo, df_proj, limiar)
    st.pyplot(fig_side, use_container_width=True)
    plt.close(fig_side)

    aba_modelo, aba_futuro = st.tabs(["Caso 1 — Modelo", "Caso 2 — Futuro"])

    with aba_modelo:
        nomes = list(modelos_dict.keys())
        if nomes:
            selecionado = st.selectbox(
                "Modelo",
                options=nomes,
                index=nomes.index(melhor) if melhor in nomes else 0,
            )
            fig_lim = montar_figura_limiares(modelos_dict[selecionado], selecionado)
            if fig_lim is not None:
                st.pyplot(fig_lim, use_container_width=True)
                plt.close(fig_lim)

            limiares_rows = modelos_dict[selecionado].get("limiares", [])
            if limiares_rows:
                st.dataframe(pd.DataFrame(limiares_rows), use_container_width=True, hide_index=True)

        st.caption(f"Relatório: `{DEFAULT_REPORT_PATH}` | Modelo: `{DEFAULT_MODEL_PATH}`")

    with aba_futuro:
        st.caption(f"Entrada: `{origem}` | Saída base: `{len(df_proj_base)}` linhas")
        fig_dist = montar_figura_distribuicao(df_proj, limiar)
        st.pyplot(fig_dist, use_container_width=True)
        plt.close(fig_dist)

        st.dataframe(
            df_proj.sort_values("prob_fraude", ascending=False).head(25),
            use_container_width=True,
            hide_index=False,
        )
        st.download_button(
            label="Baixar previsoes_futuras.csv",
            data=df_proj.to_csv(index=False).encode("utf-8"),
            file_name="previsoes_futuras.csv",
            mime="text/csv",
        )

    if caso == "Modelo":
        st.caption("Foco atual: Caso 1 — Modelo (auditoria de treino/teste).")
    else:
        st.caption("Foco atual: Caso 2 — Futuro (escoragem de lote).")


def main() -> None:
    if rodando_no_streamlit():
        rodar_streamlit()
    else:
        rodar_cli()


if __name__ == "__main__":
    main()