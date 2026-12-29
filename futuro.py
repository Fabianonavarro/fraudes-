from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from modelo import (
    DEFAULT_CHART_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_OUTPUT_PATH,
    DEFAULT_REPORT_PATH,
    DEFAULT_SAMPLE_PATH,
    escorar_dataframe,
    gerar_grafico_lado_a_lado,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Escora novas transações e gera o gráfico Atual vs. Projeção."
    )
    parser.add_argument(
        "--entrada",
        type=Path,
        default=DEFAULT_SAMPLE_PATH,
        help="Caminho do CSV de entrada (padrão: inputs/amostra_teste.csv)",
    )
    parser.add_argument(
        "--modelo",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Caminho do pipeline .joblib (padrão: results/modelo_fraude.joblib)",
    )
    parser.add_argument(
        "--limiar",
        type=float,
        default=0.60,
        help="Limiar de decisão para alerta de fraude (padrão: 0.60)",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Caminho do CSV de saída (padrão: results/previsoes_futuras.csv)",
    )
    parser.add_argument(
        "--grafico",
        type=Path,
        default=DEFAULT_CHART_PATH,
        help="Caminho do PNG lado a lado (padrão: results/atual_vs_projecao.png)",
    )
    args = parser.parse_args()

    if not args.modelo.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em {args.modelo}. Execute 'python fraude.py' antes."
        )
    if not args.entrada.exists():
        raise FileNotFoundError(
            f"Arquivo de entrada não encontrado em {args.entrada}. "
            "Execute 'python fraude.py' ou informe --entrada."
        )

    df_raw = pd.read_csv(args.entrada)
    pipeline = joblib.load(args.modelo)
    saida = escorar_dataframe(pipeline, df_raw, limiar=args.limiar)

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    saida.to_csv(args.saida, index=False)

    resumo_atual: dict = {}
    if DEFAULT_REPORT_PATH.exists():
        resumo_atual = json.loads(DEFAULT_REPORT_PATH.read_text(encoding="utf-8"))

    png_gerado = gerar_grafico_lado_a_lado(resumo_atual, saida, args.limiar, args.grafico)

    total_alertas = int(saida["alerta_fraude"].sum())
    taxa_alerta = total_alertas / max(len(saida), 1)
    print(
        f"Escoradas: {len(saida)} linhas | Alertas (limiar={args.limiar:.2f}): "
        f"{total_alertas} ({taxa_alerta:.4%}) -> {args.saida}"
    )
    if png_gerado:
        print(f"Gráfico salvo em: {png_gerado}")
    else:
        print("Gráfico ignorado: instale matplotlib no ambiente para gerar o PNG.")


if __name__ == "__main__":
    main()