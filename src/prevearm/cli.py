import argparse

import pandas as pd

from . import backtest, ons, previsao
from .base import Base
from .calendario import conferir
from .config import Config


def main(argv=None):
    p = argparse.ArgumentParser(prog="prevearm", description="Storage forecast for NEWAVE/DECOMP hydro plants")
    p.add_argument("--config", default="config.toml")
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("baixar", help="download or update the ONS history")
    b = s.add_parser("backtest", help="measure the model on past years")
    b.add_argument("--anos", nargs=2, type=int, default=[2018, None], metavar=("DE", "ATE"))
    s.add_parser("prever", help="write volume_uhe.csv for each scenario and month")
    a = p.parse_args(argv)
    cfg = Config(a.config)
    pd.set_option("display.width", 220, "display.max_columns", 40)

    if a.cmd == "baixar":
        ons.baixar(cfg["cache"] / "ons", cfg.ano_inicial)
        base = Base.carregar(cfg, refazer=True)
        print(f"history up to {base.ultimo_dia.date()}, {len(base.res)} reservoirs, {len(base.meses)} months")
        return
    base = Base.carregar(cfg)
    arq = cfg["cache"] / "erros_backtest.pkl"
    if a.cmd == "backtest":
        ate = a.anos[1] or base.meses[-1][0]
        e = backtest.rodar(base, cfg, range(a.anos[0], ate + 1))
        e.to_pickle(arq)
        r = backtest.resumo(e, base)
        r.to_csv(cfg["cache"] / "backtest.csv")
        print("Mean absolute error, percentage points of useful volume")
        print(r.unstack(0).round(1).to_string())
        r = backtest.resumo_subsistemas(e, base)
        r.to_csv(cfg["cache"] / "backtest_subsistemas.csv")
        print("\nEquivalent storage of each subsystem, points")
        print(r.loc["modelo"].round(1).to_string())
        return
    div = conferir(cfg["calendario"])
    if div:
        print("WARNING calendar file differs from the RV0 rule:", div)
    erros = pd.read_pickle(arq) if arq.exists() else None
    t, _, origem, avisos = previsao.prever(base, cfg, erros)
    for x in avisos:
        print("WARNING", x)
    print(f"start storage: {origem}")
    print(previsao.ear_por_subsistema(t, base).to_string())
    print(f"files in {cfg['saida']}")


if __name__ == "__main__":
    main()
