"""Operating range of the plants with an ANA resolution, for each month and scenario.

The range comes from the storage at the start of the month. The rules, checked in December 2026:
  Paraiba do Sul  Joint Resolution 1382/2015 (depletion stages, no named ranges)
  Paranaiba       194/2024      Grande     193/2024     Paranapanema  132/2022
  Sao Francisco   2081/2017     Tocantins  70/2021
Outflow limits are monthly means in m3/s (weekly in the Paranapanema, daily for the minimums).
"""
import numpy as np
import pandas as pd

NORMAL, ATENCAO, ALERTA, RESTRICAO = "normal", "atencao", "alerta", "restricao"
GRAVIDADE = {NORMAL: 0, ATENCAO: 1, ALERTA: 2, RESTRICAO: 3}
TOLERANCIA = 0.05  # all the resolutions accept 5% on the outflows
UMIDO_ABR, UMIDO_MAI = (12, 1, 2, 3, 4), (12, 1, 2, 3, 4, 5)


def _regra(sistema, resolucao, umido, faixas, maximo_umido, maximo_seco=None, minimo_umido=None, minimo_seco=None):
    """faixas: [(name, lowest storage %)] from the best to the worst; limits: {range: m3/s}."""
    return dict(sistema=sistema, resolucao=resolucao, umido=umido, faixas=faixas,
                maximo=(maximo_umido, maximo_umido if maximo_seco is None else maximo_seco),
                minimo=(minimo_umido or {}, (minimo_umido or {}) if minimo_seco is None else minimo_seco))


def _tres(a, b):
    return [(NORMAL, a), (ATENCAO, b), (RESTRICAO, 0)]


def _quatro(a, b, c):
    return [(NORMAL, a), (ATENCAO, b), (ALERTA, c), (RESTRICAO, 0)]


REGRAS = {
    24: _regra("Paranaiba", "194/2024", UMIDO_ABR, _tres(50, 20),
               {ATENCAO: 140, RESTRICAO: 140}, {ATENCAO: 786, RESTRICAO: 524}),
    31: _regra("Paranaiba", "194/2024", UMIDO_ABR, _tres(40, 20),
               {ATENCAO: 784, RESTRICAO: 490}, {ATENCAO: 1960, RESTRICAO: 1470}),
    6: _regra("Grande", "193/2024", UMIDO_ABR, _tres(50, 20),
              {ATENCAO: 500, RESTRICAO: 400}, {ATENCAO: 846, RESTRICAO: 400}),
    7: _regra("Grande", "193/2024", UMIDO_ABR, _tres(70, 30),
              {ATENCAO: 500, RESTRICAO: 400}, {RESTRICAO: 400}),
    47: _regra("Paranapanema", "132/2022", UMIDO_ABR, _quatro(40, 30, 25), {ATENCAO: 182, ALERTA: 147, RESTRICAO: 90}),
    49: _regra("Paranapanema", "132/2022", UMIDO_ABR, _quatro(40, 30, 20), {ATENCAO: 322, ALERTA: 161, RESTRICAO: 127}),
    61: _regra("Paranapanema", "132/2022", UMIDO_ABR, _quatro(40, 20, 15), {ATENCAO: 990, ALERTA: 730, RESTRICAO: 405}),
    # The maximum in the attention range comes from the yearly security curves, not from the resolution
    156: _regra("Sao Francisco", "2081/2017", UMIDO_ABR, _tres(60, 30), {}, {},
                {NORMAL: 150, ATENCAO: 150, RESTRICAO: 100}),
    169: _regra("Sao Francisco", "2081/2017", UMIDO_ABR, _tres(60, 20), {}, {ATENCAO: 1000},
                {NORMAL: 800, ATENCAO: 800, RESTRICAO: 700}),
    251: _regra("Tocantins", "70/2021", UMIDO_MAI, _tres(20, 0)[:2], {ATENCAO: 397}, {ATENCAO: 794, ALERTA: 397},
                {NORMAL: 100, ATENCAO: 100}, {NORMAL: 300, ATENCAO: 300, ALERTA: 300}),
}
# In the dry season Serra da Mesa has one range more, below 10%
SECO = {251: [(NORMAL, 20), (ATENCAO, 10), (ALERTA, 0)]}
# Lowest storage (%) while the reference plant is in the normal or attention range
PISOS = {33: (15, 31), 17: (15, 6), 18: (15, 6), 172: (30, 169)}
# Paraiba do Sul: lowest storage (%) of each reservoir in the 1st, 2nd and 3rd depletion stages
ESTAGIOS = {123: (30, 30, 30), 122: (70, 40, 10), 121: (80, 40, 5), 120: (80, 50, 20)}
NOME_ESTAGIO = ("estagio 1", "estagio 2", "estagio 3", "abaixo do estagio 3")


def faixa(usina, volume, mes):
    r = REGRAS[usina]
    f = r["faixas"] if mes in r["umido"] else SECO.get(usina, r["faixas"])
    return next((n for n, piso in f if volume >= piso), f[-1][0])


def limites(usina, nome, mes):
    """Maximum and minimum outflow (m3/s) of the range; NaN where the resolution gives no number."""
    r = REGRAS[usina]
    k = 0 if mes in r["umido"] else 1
    return r["maximo"][k].get(nome, np.nan), r["minimo"][k].get(nome, np.nan)


def estagio(volumes):
    """Stage (0 to 3) of the Paraiba do Sul: it moves on when every reservoir has reached the
    minimum of the current one (5% tolerance)."""
    e = 0
    while e < 3 and all(volumes[i] <= p[e] * (1 + TOLERANCIA) for i, p in ESTAGIOS.items()):
        e += 1
    return e


def _mudanca(antes, agora, ordem):
    if antes is None or antes == agora:
        return ""
    return ("piorou" if ordem(agora) > ordem(antes) else "melhorou") + f": {antes} -> {agora}"


def sinalizar(t, v):
    """t: storage table, v: outflow table of the forecast. One row per scenario, month and plant."""
    q = v.set_index(["cenario", "ano", "mes", "usina"]).defluente_m3s.to_dict()
    nome = t.drop_duplicates("usina").set_index("usina").nome
    faixa_erro = "p10" in t
    linhas = []
    for cen, g in t.groupby("cenario", sort=False):
        antes = {}
        for (a, m), x in g.groupby(["ano", "mes"]):
            x = x.set_index("usina")
            vol, atual = x.volume_pct, {}

            def linha(u, sistema, res, f, ordem, **k):
                linhas.append(dict(cenario=cen, ano=a, mes=m, sistema=sistema, resolucao=res, usina=u, nome=nome[u],
                                   volume_pct=vol[u], faixa=f, mudanca=_mudanca(antes.get(u), f, ordem), **k))
                antes[u] = f

            for u, r in REGRAS.items():
                if u not in vol:
                    continue
                f = atual[u] = faixa(u, vol[u], m)
                mx, mn = limites(u, f, m)
                d = q.get((cen, a, m, u), np.nan)
                alerta = ("acima do maximo" if d > mx * (1 + TOLERANCIA) else
                          "abaixo do minimo" if d < mn * (1 - TOLERANCIA) else "")
                erro = dict(faixa_p10=faixa(u, x.p10[u], m), faixa_p90=faixa(u, x.p90[u], m)) if faixa_erro else {}
                linha(u, r["sistema"], r["resolucao"], f, GRAVIDADE.get, **erro, vazao_maxima=mx, vazao_minima=mn,
                      defluente_previsto=d, alerta=alerta)
            for u, (piso, ref) in PISOS.items():
                if u in vol and ref in atual:
                    vale = atual[ref] != RESTRICAO
                    f = "sem piso" if not vale else "acima do piso" if vol[u] >= piso else "abaixo do piso"
                    linha(u, REGRAS[ref]["sistema"], REGRAS[ref]["resolucao"], f, lambda n: n == "abaixo do piso",
                          alerta=f"piso de {piso}%" if f == "abaixo do piso" else "")
            if all(u in vol for u in ESTAGIOS):
                e = estagio(vol)
                for u, p in ESTAGIOS.items():
                    abaixo = vol[u] < p[min(e, 2)] * (1 - TOLERANCIA)
                    linha(u, "Paraiba do Sul", "1382/2015", NOME_ESTAGIO[e], NOME_ESTAGIO.index,
                          alerta=f"abaixo do minimo do estagio ({p[min(e, 2)]}%)" if abaixo else "")
    return pd.DataFrame(linhas)
