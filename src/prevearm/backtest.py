"""Backtest: train on the years before, start each January..December, run up to 12 months ahead.

Natural flows and load are the observed ones, because in use they are scenario inputs. The error
is therefore the error of the operation, not of the flow forecast.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .modelo import Modelo, minimo_pp, sinal_demanda


def _ano(args):
    base, cfg, ano, h_max = args
    mod = Modelo(base, cfg, ate_ano=ano)
    anos, meses = (base.meses.get_level_values(k).values for k in (0, 1))
    dem = sinal_demanda(base.demanda)
    mpp = minimo_pp(cfg, anos, meses)
    ini = np.where(anos == ano)[0]
    S = base.s0[mod.res].iloc[ini].reset_index(drop=True)
    an_tudo = mod.anomalia(base.natural, meses)
    an = an_tudo.iloc[ini - 1].reset_index(drop=True)
    treino = anos < ano
    clima = base.s1[mod.res][treino].groupby(meses[treino]).mean()
    out = []
    for h in range(h_max):
        vale = ini + h < len(anos)
        ini, S, an = ini[vale], S[vale].reset_index(drop=True), an[vale].reset_index(drop=True)
        if not len(ini):
            break
        k = ini + h
        S, _, an = mod.passo(S, base.natural.iloc[k].reset_index(drop=True), meses[k], base.dias[k],
                             dem[k], mpp[k], an)
        real = base.s1[mod.res].iloc[k].values
        for nome, prev in (("modelo", S.values), ("media_do_mes", clima.reindex(meses[k]).values),
                           ("persistencia", base.s0[mod.res].iloc[ini].values)):
            e = pd.DataFrame(prev - real, columns=mod.res)
            e.insert(0, "metodo", nome)
            e.insert(1, "horizonte", h + 1)
            e.insert(2, "ano_inicio", ano)
            e.insert(3, "mes_alvo", meses[k] % 12 + 1)  # state at the RV0 of the next month
            e = e.join(pd.DataFrame(real, columns=[f"real_{i}" for i in mod.res]))
            out.append(e)
    return pd.concat(out, ignore_index=True)


def rodar(base, cfg, anos, h_max=12, paralelo=True):
    tarefas = [(base, cfg, a, h_max) for a in anos]
    if paralelo:
        with ProcessPoolExecutor() as ex:
            return pd.concat(ex.map(_ano, tarefas), ignore_index=True)
    return pd.concat(map(_ano, tarefas), ignore_index=True)


def resumo(erros, base):
    """Mean absolute error (percentage points) by method and horizon."""
    w = base.ear_max.reindex(base.res).fillna(0)
    w = w / w.sum()
    e = erros[base.res]
    d = pd.DataFrame({
        "metodo": erros.metodo, "horizonte": erros.horizonte,
        "media_usinas": e.abs().mean(axis=1),
        "ponderado_energia": (e.abs() * w).sum(axis=1),
        "ear_sistema": (e * w).sum(axis=1).abs(),
    })
    return d.groupby(["metodo", "horizonte"]).mean()


def resumo_subsistemas(erros, base):
    """Error of the equivalent storage of each subsystem, against the same equivalent computed with
    the observed volumes: mean absolute error and mean error (points)."""
    e = erros
    real = e[[f"real_{i}" for i in base.res]].set_axis(base.res, axis=1).astype(float).fillna(0)
    prev = (real + e[base.res].astype(float).fillna(0)).clip(0, 100)
    d = base.energia.percentual(prev) - base.energia.percentual(real)
    k = [e.metodo, e.horizonte]
    return pd.concat({"erro_absoluto": d.abs().groupby(k).mean(), "erro_medio": d.groupby(k).mean()}, axis=1)
