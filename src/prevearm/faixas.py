"""Operating range of the plants with an ANA resolution, for each month and scenario.

The range comes from the storage at the start of the month. The rules, checked in December 2026:
  Paraiba do Sul  Joint Resolution 1382/2015 (depletion stages, no named ranges)
  Paranaiba       194/2024      Grande     193/2024     Paranapanema  132/2022
  Sao Francisco   2081/2017     Tocantins  70/2021
Outflow limits are monthly means in m3/s (weekly in the Paranapanema, daily for the minimums).
"""
from pathlib import Path

import numpy as np
import pandas as pd

SOBRADINHO = 169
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
    # The maximum in the attention range comes from the yearly security curves
    156: _regra("Sao Francisco", "2081/2017", UMIDO_ABR, _tres(60, 30), {}, {},
                {NORMAL: 150, ATENCAO: 150, RESTRICAO: 100}),
    169: _regra("Sao Francisco", "2081/2017", UMIDO_ABR, _tres(60, 20), {RESTRICAO: 900}, None,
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


def ler_curvas(arquivo):
    """{(plant, month): [(storage % up to which it applies, m3/s)]} of the Sao Francisco security curves."""
    r, cab = {}, None
    for l in Path(arquivo).read_text(encoding="utf-8").splitlines():
        c = l.split("#")[0].strip().split(";")
        if c[0] == "usina":
            cab = [float(x) for x in c[2:]]
        elif len(c) > 2 and c[0] != "acrescimo":
            r[int(c[0]), int(c[1])] = [(float(x), q) for x, q in zip(c[2:], cab) if x.strip()]
    return r


def ler_acrescimo(arquivo):
    """{month: m3/s} that Sobradinho releases on top of the outflow at Xingo; empty if the file has none."""
    c = [l.split("#")[0].strip().split(";") for l in Path(arquivo).read_text(encoding="utf-8").splitlines()]
    return {int(x[1]): float(x[2]) for x in c if x[0] == "acrescimo"}


def maxima(u, volume, mes, outorga, curvas, perda=0.0):
    """Maximum monthly outflow (m3/s) of a plant for its storage at the start of the month.

    Normal: the licensed maximum. Attention or worse: the number of the resolution or, in the Sao
    Francisco attention range, of the security curve. The curve of Sobradinho is given at Xingo, so
    the water lost on the way (evaporation and withdrawals) is added.
    """
    f = faixa(u, volume, mes)
    if f == ATENCAO and (u, mes) in curvas:
        c = curvas[u, mes]
        x = next((q for v, q in c if volume <= v), c[-1][1])
    else:
        x = limites(u, f, mes)[0]
    if np.isnan(x):
        return outorga[u]
    return x + (perda if u == SOBRADINHO else 0)


def maximos(S, mes, outorga, curvas, perda=0.0):
    """Maximum outflow of each plant with a range; rows and columns as in S."""
    return pd.DataFrame({u: [maxima(u, v, mes, outorga, curvas, perda) for v in S[u]] for u in REGRAS if u in S},
                        index=S.index)


def minimo_xingo(S):
    """Minimum outflow at Xingo (m3/s), set by the range of Sobradinho."""
    return np.select([S[SOBRADINHO] >= 60, S[SOBRADINHO] >= 20], [1100.0, 800.0], 700.0)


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


def sinalizar(t, v, maximo):
    """t: storage table, v: outflow table, maximo(plant, storage, month): maximum outflow.
    One row per scenario, month and plant."""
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
                mx, mn = maximo(u, vol[u], m), limites(u, f, m)[1]
                d = q.get((cen, a, m, u), np.nan)
                alerta = (("vertimento" if f == NORMAL else "acima do maximo") if d > mx * (1 + TOLERANCIA) else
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


ROTULO = {NORMAL: "Normal", ATENCAO: "Atenção", ALERTA: "Alerta", RESTRICAO: "Restrição",
          "acima do piso": "Acima do piso", "abaixo do piso": "Abaixo do piso", "sem piso": "Sem piso",
          "estagio 1": "1", "estagio 2": "2", "estagio 3": "3", "abaixo do estagio 3": "Abaixo do 3"}
COR = {NORMAL: "C6E7CB", ATENCAO: "FFE08A", ALERTA: "F9B26B", RESTRICAO: "EE8A80",
       "acima do piso": "E6EEE8", "abaixo do piso": "EE8A80", "sem piso": "EEEEEE",
       "estagio 1": "C6E7CB", "estagio 2": "FFE08A", "estagio 3": "F9B26B", "abaixo do estagio 3": "EE8A80"}
MESES = "jan fev mar abr mai jun jul ago set out nov dez".split()


def planilha(f, arquivo):
    """Coloured table of the ranges: plant and scenario in the rows, months in the columns."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    wb = Workbook()
    ordem = {u: n for n, u in enumerate([24, 31, 33, 6, 7, 17, 18, 47, 49, 61, 156, 169, 172, 251, 123, 122, 121, 120])}
    cens = list(dict.fromkeys(f.cenario))
    f = f.assign(o=f.usina.map(ordem), c=f.cenario.map(cens.index))
    meses = sorted(set(zip(f.ano, f.mes)))
    cel = {(r.cenario, r.usina, r.ano, r.mes): (r.faixa, r.volume_pct) for r in f.itertuples()}
    centro = Alignment(horizontal="center", vertical="center", wrap_text=True)
    lado = Side(style="thin", color="FFFFFF")
    forte = Side(style="medium", color="7F7F7F")
    for k, (titulo, chave) in enumerate((("Por usina", ["o", "c"]), ("Por cenário", ["c", "o"]))):
        w = wb.active if k == 0 else wb.create_sheet()
        w.title = titulo
        w["A1"] = "Faixa de operação das resoluções da ANA no início de cada mês (sábado da RV0) e volume útil previsto"
        w["A1"].font = Font(bold=True, size=13)
        w["A2"] = ("Paraíba do Sul: estágio de deplecionamento (1, 2 ou 3). São Simão, Marimbondo, A. Vermelha e Itaparica "
                   "não têm faixa, só um piso de volume. Xingó segue a faixa de Sobradinho.")
        for j, t in enumerate(["Sistema", "Usina", "Cenário"] + [f"{MESES[m - 1]}/{a % 100}" for a, m in meses], 1):
            x = w.cell(4, j, t)
            x.font, x.fill, x.alignment = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="404040"), centro
        n, grupo = 4, None
        for r in f.drop_duplicates(["cenario", "usina"]).sort_values(chave).itertuples():
            n += 1
            novo = getattr(r, chave[0]) != grupo
            grupo = getattr(r, chave[0])
            for j, t in enumerate((r.sistema, r.nome, r.cenario), 1):
                w.cell(n, j, t).alignment = Alignment(vertical="center")
            for j, (a, m) in enumerate(meses, 4):
                fx, v = cel[r.cenario, r.usina, a, m]
                x = w.cell(n, j, f"{ROTULO[fx]}\n{v:.0f}%")
                x.fill, x.alignment, x.font = PatternFill("solid", fgColor=COR[fx]), centro, Font(size=9)
            for j in range(1, 4 + len(meses)):
                w.cell(n, j).border = Border(top=forte if novo else lado, left=lado, right=lado)
            w.row_dimensions[n].height = 26
        for col, larg in zip("ABC", (16, 17, 10)):
            w.column_dimensions[col].width = larg
        for j in range(4, 4 + len(meses)):
            w.column_dimensions[w.cell(4, j).column_letter].width = 11.5
        w.freeze_panes = "D5"
        w.auto_filter.ref = f"A4:{w.cell(n, 3 + len(meses)).coordinate}"
        w.page_setup.orientation, w.page_setup.fitToWidth, w.page_setup.fitToHeight = "landscape", 1, 0
        w.sheet_properties.pageSetUpPr.fitToPage = True
    wb.save(arquivo)
