"""Forecast for the prevs scenarios and writing of the volume_uhe.csv files."""
import numpy as np
import pandas as pd

from . import decks as dk
from .cadastro import FUNIL, ITAPARICA, POR_MEDIA, SANTA_CECILIA, TUCURUI
from .calendario import proximo, rv0, semanas
from .faixas import ler_acrescimo, ler_curvas, maxima, maximos, minimo_xingo, planilha, sinalizar
from .modelo import Modelo

CABECALHO = ("# ID;VOLUME;TIPO: 0 - altera percentualmente o valor, 1 - aplica o valor percentual "
             "de volume, 2 - soma percentualmente ao volume útil")


def ler_template(arquivo):
    """Plant codes, in file order."""
    linhas = arquivo.read_text(encoding="utf-8-sig").splitlines()
    return [int(l.split(";")[0]) for l in linhas if l.split(";")[0].strip().isdigit()]


def escrever(arquivo, volumes):
    linhas = [CABECALHO] + [f"{i};{round(v, 1):g};1" for i, v in volumes.items()] + ["FIM;;"]
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    arquivo.write_bytes(("\r\n".join(linhas) + "\r\n").encode("utf-8"))


def estado_inicial(base, cfg, ano, mes, avisos):
    """Storage at the RV0 of the first month: the deck's UH records, else the ONS observation."""
    d = dk.pasta_deck(cfg["decks"], "DC", ano, mes)
    arq = dk.achar(d, *(f"dadger.rv{r}" for r in range(6))) if d else None
    if arq:
        return dk.volumes_iniciais(arq), f"UH of {d.name}"
    dia = min(rv0(ano, mes) - pd.Timedelta(days=1), base.ultimo_dia)
    avisos.append(f"no DECOMP deck for {ano}-{mes:02d}: start storage from ONS on {dia.date()}")
    return base.diario.loc[dia].clip(0, 100).dropna().to_dict(), f"ONS {dia.date()}"


def _tetos(cfg, base, meses, avisos):
    """Cap (%) at the end of each operating month, the eve of the next RV0.

    VE is weekly, so the cap is the VE of the week that ends that day. VMAXT of modif.dat stands for the
    week with the last calendar day, usually the next one, so it is used only for plants with no VE.
    """
    r = {}
    for a, m in meses:
        nw, dc = (dk.pasta_deck(cfg["decks"], p, a, m) for p in ("NW", "DC"))
        modif = dk.achar(nw, "modif.dat") if nw else None
        dadger = dk.achar(dc, *(f"dadger.rv{k}" for k in range(6))) if dc else None
        lim = dk.volume_maximo(modif, a, m) if modif else {}
        if dadger:
            n = semanas(a, m)
            lim |= {i: v[min(n, len(v)) - 1] for i, v in dk.volumes_espera(dadger).items()}
        if not lim:
            avisos.append(f"no flood control limits found for {a}-{m:02d}")
        r[a, m] = pd.Series({i: lim.get(i, 100.0) for i in base.res}, dtype=float)
    return r


def _curva_tucurui(cfg, meses):
    """Tucurui storage (%) at the end of each month in which the deck declares its curve (HV 101).

    The next-to-last stage of the month's deck is the restriction for the RV0 week of the next month.
    """
    r = {}
    for a, m in meses:
        dc = dk.pasta_deck(cfg["decks"], "DC", a, m)
        dadger = dk.achar(dc, *(f"dadger.rv{k}" for k in range(6))) if dc else None
        inf, sup = dk.curva_declarada(dadger, TUCURUI) if dadger else (None, None)
        if inf and inf == sup:
            r[a, m] = {TUCURUI: inf / cfg.tucurui_vu * 100}
    return r


def _demanda(cfg, meses, avisos):
    """Seasonal net-load signal of the decks.

    Deck and ONS net loads differ in level (curtailment, small plants), so only the shape inside
    the deck is used: each month against the mean of the horizon's first 12 months.
    """
    v = {}
    for a, m in meses:
        nw = dk.pasta_deck(cfg["decks"], "NW", a, m)
        s = dk.achar(nw, "sistema.dat") if nw else None
        v[a, m] = dk.demanda_liquida(s, a, m) if s else None
    if len(meses) < 12 or any(x is None for x in v.values()):
        avisos.append("net load needs sistema.dat for 12 months: signal set to neutral")
        return dict.fromkeys(meses, 0.0)
    ref = np.mean([v[k] for k in meses[:12]])
    return {k: float(np.log(x / ref)) for k, x in v.items()}


def prever(base, cfg, erros=None):
    """Run every scenario. Returns a long table and writes one volume_uhe.csv per month."""
    avisos = []
    cenarios = dk.listar_prevs(cfg["prevs"])
    meses = sorted(set().union(*cenarios.values()))
    for a, b in zip(meses, meses[1:]):
        if b != proximo(*a):
            raise SystemExit(f"prevs jump from {a} to {b}")
    inc = [c for c, f in cenarios.items() if sorted(f) != meses]
    if inc:
        raise SystemExit(f"scenarios without all the months: {inc}")
    nomes = list(cenarios)
    mod = Modelo(base, cfg)
    nos = base.rede.nos

    uh, origem = estado_inicial(base, cfg, *meses[0], avisos)
    obs = base.diario.iloc[-1].clip(0, 100)
    # A reservoir absent from the deck or with 0 in it may still be real: use the observation
    s = pd.Series({i: uh.get(i, obs[i]) for i in base.res}, dtype=float).clip(0, 100)
    S = pd.DataFrame([s] * len(nomes), index=nomes)

    tetos = _tetos(cfg, base, meses, avisos)
    seguranca = ler_curvas(cfg["curvas_seguranca"])
    acrescimo = ler_acrescimo(cfg["curvas_seguranca"])  # without it, the loss seen in the history of the month
    ate_xingo = lambda m: acrescimo.get(m, float(np.nan_to_num(mod.perda[ITAPARICA].get(m, 0))))
    curva = _curva_tucurui(cfg, meses)
    dem = _demanda(cfg, meses, avisos)
    # natural flow anomaly of the month before the first one
    ult = base.natural.iloc[[-1]]
    if proximo(*base.meses[-1]) != meses[0]:
        avisos.append(f"ONS history ends at {base.meses[-1]}, not at the month before the first prevs")
    a0 = mod.anomalia(ult, [base.meses[-1][1]])
    an = pd.DataFrame([a0.iloc[0]] * len(nomes), index=nomes)

    ids = ler_template(cfg["template"])
    linhas, vazoes = [], []

    def gravar(k, S, h):
        for c in nomes:
            vol = {}
            for i in ids:
                if h == 0:
                    v = uh.get(i, S.at[c, i] if i in S else 0.0)
                elif i in S.columns:
                    v = S.at[c, i]
                else:
                    v = mod.media.get(i, 0.0) if i in POR_MEDIA else 0.0
                vol[i] = float(np.clip(np.nan_to_num(v), 0, 100))
            if k in dem:  # the last state has no deck of its own
                escrever(cfg["saida"] / c / f"{k[0]}{k[1]:02d}" / "volume_uhe.csv", vol)
            for i, v in vol.items():
                if i in S.columns or i in POR_MEDIA:
                    linhas.append((c, k[0], k[1], rv0(*k), h, i, base.cad.nome.get(i, ""), base.sub.get(i, ""), round(v, 1)))

    gravar(meses[0], S, 0)
    for h, k in enumerate(meses, 1):
        prevs = [dk.ler_prevs(cenarios[c][k]) for c in nomes]
        nat = pd.DataFrame([dk.natural_dos_prevs(p, *k, nos, base.cad.posto) for p in prevs], index=nomes)
        # Santa Cecilia needs 190 m3/s (71 downstream and 119 pumped); Funil covers what the basin in between does not
        sc = np.array([dk.natural_dos_prevs(p, *k, [SANTA_CECILIA], base.cad.posto)[SANTA_CECILIA] for p in prevs])
        min_funil = np.maximum(190 - (sc - nat[FUNIL].values), 70)
        teto = pd.DataFrame([tetos[k]] * len(nomes), index=nomes)
        S, D, an = mod.passo(S, nat, k[1], semanas(*k) * 7, dem[k], cfg.min_pp, an, teto, cfg.min_jupia, curva.get(k),
                             maximos(S, k[1], base.cad.outorga, seguranca, ate_xingo(k[1])),
                             minimo_xingo(S), min_funil)
        for i, x in curva.get(k, {}).items():
            falta = [c for c in nomes if S.at[c, i] < x - 0.1]
            if falta:
                avisos.append(f"plant {i} cannot reach its declared curve at the end of {k[0]}-{k[1]:02d}: {falta}")
        for c in nomes:
            vazoes += [(c, *k, i, base.cad.nome.get(i, ""), round(nat.at[c, i]), round(D.at[c, i])) for i in nos]
        gravar(proximo(*k), S, h)

    t = pd.DataFrame(linhas, columns=["cenario", "ano", "mes", "rv0", "horizonte", "usina", "nome", "subsistema", "volume_pct"])
    if erros is not None:  # 80% band from the backtest errors at the same horizon
        e = erros[erros.metodo == "modelo"]
        col = [c for c in e.columns if isinstance(c, (int, np.integer))]
        q = e.groupby("horizonte")[col].quantile([0.1, 0.9]).stack()
        faixa = lambda p: [q.get((min(h, 12), p, i), np.nan) if h else 0 for h, i in zip(t.horizonte, t.usina)]
        t["p10"] = (t.volume_pct - faixa(0.9)).clip(0, 100).round(1)
        t["p90"] = (t.volume_pct - faixa(0.1)).clip(0, 100).round(1)
    cfg["saida"].mkdir(parents=True, exist_ok=True)
    t.to_csv(cfg["saida"] / "resumo_volumes.csv", sep=";", decimal=",", index=False, encoding="utf-8-sig")
    ref = equivalente_res319(t, base)
    if (ref < 30).any(axis=None):
        avisos.append("Furnas + Emborcacao + Nova Ponte below 30%: ANA Resolution 319/2026 lets ANA lower the "
                      f"Jupia and Porto Primavera minimums. Scenarios: {list(ref.index[(ref < 30).any(axis=1)])}")
    ear_por_subsistema(t, base).stack(["ano", "mes"], future_stack=True).rename("ear_pct").reset_index().to_csv(
        cfg["saida"] / "resumo_ear.csv", sep=";", decimal=",", index=False, encoding="utf-8-sig")
    v = pd.DataFrame(vazoes, columns=["cenario", "ano", "mes", "usina", "nome", "natural_m3s", "defluente_m3s"])
    v.to_csv(cfg["saida"] / "resumo_vazoes.csv", sep=";", decimal=",", index=False, encoding="utf-8-sig")
    f = sinalizar(t, v, lambda u, x, m: maxima(u, x, m, base.cad.outorga, seguranca, ate_xingo(m)))
    planilha(f, cfg["saida"] / "faixas_ana.xlsx")
    f.to_csv(
        cfg["saida"] / "flags_ana.csv", sep=";", decimal=",", index=False, encoding="utf-8-sig")
    return t, v, origem, avisos


def ear_por_subsistema(t, base):
    """Equivalent storage (%) of each subsystem, ONS accounting."""
    v = t.pivot_table(index=["cenario", "ano", "mes"], columns="usina", values="volume_pct")
    return base.energia.percentual(v).round(1).rename_axis("subsistema", axis=1).stack().unstack(["ano", "mes"])


def equivalente_res319(t, base):
    """Reference reservoir of ANA Resolution 319/2026: useful volumes of Furnas, Emborcacao and Nova Ponte."""
    w = base.cad.vol_util[[6, 24, 25]]
    v = t.pivot_table(index=["cenario", "ano", "mes"], columns="usina", values="volume_pct")[[6, 24, 25]]
    return ((v * w).sum(axis=1) / w.sum()).round(1).unstack(["ano", "mes"])
