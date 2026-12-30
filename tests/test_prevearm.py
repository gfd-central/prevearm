from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from prevearm import decks, previsao
from prevearm.cadastro import Rede
from prevearm.calendario import proximo, rv0, semanas
from prevearm.modelo import HM3, Modelo

RES = [6, 34, 275]
JUS = {6: 7, 7: 34, 34: 45, 45: 46, 46: 66, 66: 0, 275: 0}


@pytest.mark.parametrize("k, dia", [((2027, 1), "2026-12-26"), ((2026, 8), "2026-08-01"), ((2027, 5), "2027-05-01")])
def test_rv0(k, dia):
    assert rv0(*k) == pd.Timestamp(dia)


def test_semanas_cobrem_o_calendario():
    k, d = (2024, 1), rv0(2024, 1)
    for _ in range(60):
        assert semanas(*k) in (4, 5)
        d += pd.Timedelta(weeks=semanas(*k))
        k = proximo(*k)
        assert d == rv0(*k)


def test_rede_pula_usina_sem_reservatorio():
    r = Rede(RES, JUS)
    assert r.jus[6] == 34 and r.mon[45] == [34] and r.acima_pp == [6, 34]
    nat = pd.DataFrame({6: [100.0], 34: [350.0], 45: [500.0], 46: [600.0], 66: [900.0], 275: [80.0]})
    inc = r.incremental(nat).iloc[0]
    assert inc[34] == 250 and inc[46] == 100 and inc[275] == 80


def test_rede_acusa_ciclo():
    with pytest.raises(ValueError):
        Rede([1], {1: 2, 2: 3, 3: 2})


@pytest.fixture(scope="module")
def modelo():
    """15 years of a synthetic system operated by a simple rule."""
    rng = np.random.default_rng(0)
    meses = pd.MultiIndex.from_tuples([(a, m) for a in range(2010, 2025) for m in range(1, 13)], names=["ano", "mes"])
    n, mes = len(meses), meses.get_level_values(1).values
    rede = Rede(RES, JUS)
    saz = 1 + 0.6 * np.cos(2 * np.pi * (mes - 2) / 12)
    inc = {i: q * saz * np.exp(rng.normal(0, 0.3, n)) for i, q in
           {6: 900, 34: 3000, 45: 800, 46: 900, 66: 2500, 275: 9000}.items()}
    nat = pd.DataFrame(index=meses)
    for i in rede.ordem:
        nat[i] = inc[i] + sum(nat[k] for k in rede.mon[i])
    vu = {6: 17000.0, 34: 5500.0, 275: 39000.0}
    dias = np.array([semanas(*k) * 7 for k in meses])
    s0, s1, d = {i: np.zeros(n) for i in RES}, {i: np.zeros(n) for i in RES}, {i: np.zeros(n) for i in rede.nos}
    s = dict.fromkeys(RES, 60.0)
    for t in range(n):
        for i in rede.ordem:
            q = inc[i][t] + sum(d[k][t] for k in rede.mon[i])
            if i in RES:
                c = dias[t] * HM3 * 100 / vu[i]
                fim = np.clip(s[i] + (q - q * (0.6 + 0.6 * s[i] / 100)) * c, 0, 100)
                s0[i][t], s1[i][t], d[i][t] = s[i], fim, q - (fim - s[i]) / c
                s[i] = fim
            else:
                d[i][t] = q
    df = lambda x: pd.DataFrame(x, index=meses)
    base = SimpleNamespace(
        rede=rede, vu=vu, res=RES, meses=meses, natural=nat[rede.nos], defl=df(d), s0=df(s0), s1=df(s1), dias=dias,
        demanda=pd.Series(60000.0, index=meses), diario=pd.DataFrame(index=pd.date_range("2010-01-01", "2024-12-31")))
    cfg = SimpleNamespace(decaimento=5.0, ridge=1.0, usar_demanda=True, min_jupia=3300, min_pp=3900, reserva=10,
                          pp_hist={0: 3900})
    return Modelo(base, cfg), base


def _passo(mod, nat, s0=60.0, **kw):
    S = pd.DataFrame({i: [s0] * len(nat) for i in RES})
    an = pd.DataFrame(0.0, index=S.index, columns=mod.rede.nos)
    return S, *mod.passo(S, nat.reset_index(drop=True), 8, 28, 0.0, 3900, an, min_jupia=3300, **kw)


def test_aprende_a_regra(modelo, monkeypatch):
    mod, base = modelo
    monkeypatch.setattr(mod.cfg, "reserva", 100)  # the synthetic rule ignores the downstream minimums
    k = np.arange(100, 170)
    an = mod.anomalia(base.natural, base.meses.get_level_values(1)).shift(1).fillna(0)
    F, _, _ = mod.passo(base.s0.iloc[k], base.natural.iloc[k], base.meses.get_level_values(1)[k], base.dias[k],
                        0.0, 3900, an.iloc[k])
    assert (F - base.s1.iloc[k]).abs().mean().max() < 6


def test_balanco_hidrico_fecha(modelo):
    mod, base = modelo
    nat = base.natural.iloc[[91, 103]]
    S, F, D, _ = _passo(mod, nat)
    inc = mod.rede.incremental(nat).reset_index(drop=True)
    for i in RES:
        c = 28 * HM3 * 100 / mod.vu[i]
        entra = inc[i] + sum(D[k] for k in mod.rede.mon[i]) - np.nan_to_num(mod.perda[i][8])
        np.testing.assert_allclose(F[i] - S[i], (entra - D[i]) * c, atol=1e-6)


def test_minimos_puxam_a_cabeceira(modelo, monkeypatch):
    mod, base = modelo
    nat = base.natural.iloc[[91]] * 0.25
    _, F, D, _ = _passo(mod, nat)
    assert D[45].iloc[0] >= 3300 - 1e-6 and D[46].iloc[0] >= 3900 - 1e-6
    monkeypatch.setattr(mod.cfg, "reserva", 100)  # nothing available: storage is not touched
    _, F2, D2, _ = _passo(mod, nat)
    assert D2[46].iloc[0] < 3900 and (F[[6, 34]] < F2[[6, 34]]).all(axis=None)
    assert F[275].iloc[0] == F2[275].iloc[0]


def test_respeita_teto(modelo):
    mod, base = modelo
    teto = pd.DataFrame({i: [50.0] for i in RES})
    _, F, _, _ = _passo(mod, base.natural.iloc[[91]] * 3, teto=teto)
    assert (F <= 50 + 1e-9).all(axis=None)


def test_dadger(tmp_path):
    f = tmp_path / "dadger.rv0"
    f.write_text("UH  260  10                                                            NW\n"
                 "UH    1  10        80.17               1\nUH    2  10            0               1\n"
                 "VE    1  95.2095.2096.8098.40\nVE   77  100.0100.0\nVE    6   96.2 96.2 96.2\n")
    assert decks.volumes_iniciais(f) == {1: 80.17, 2: 0.0}
    assert decks.volumes_espera(f) == {1: [95.2, 95.2, 96.8, 98.4], 77: [100, 100], 6: [96.2] * 3}


@pytest.mark.parametrize("ponto", [".", " "])
def test_sistema(tmp_path, ponto):
    lin = lambda v: "2027 " + "".join(f"  {v:>5}{ponto}" for _ in range(12)) + "\n"
    f = tmp_path / "sistema.dat"
    f.write_text(" MERCADO DE ENERGIA TOTAL\n XXX\n       XXXJAN. XXXFEV.\n   1\n" + lin(50000)
                 + "POS " + lin(1)[4:] + "   2\n" + lin(14000) + " 999\n GERACAO DE USINAS NAO SIMULADAS\n XXX\n"
                 + "   1    1  PCH\n" + lin(3000) + "   1    3  EOL\n" + lin(10000) + "   1    4  UFV\n" + lin(5000)
                 + "   1    8  UFV MMGD\n" + lin(9000) + " 999\n")
    assert decks.demanda_liquida(f, 2027, 1) == decks.demanda_liquida(f, 2027, 12) == 49000
    assert decks.demanda_liquida(f, 2030, 1) is None


def test_modif(tmp_path):
    f = tmp_path / "modif.dat"
    f.write_text(" USINA    1      CAMARGOS\n VAZMIN  34\n VMAXT     1 2027  96.800 '%'\n VMAXT     2 2027 98.4 '%'\n")
    assert decks.volume_maximo(f, 2027, 1) == {1: 96.8}


def test_prevs_so_usa_as_semanas_do_mes(tmp_path):
    f = tmp_path / "202702-prevs-seca.rv0"
    f.write_text("     1    1  10  20  30  40 999 999\n")
    assert semanas(2027, 2) == 4
    assert decks.natural_dos_prevs(decks.ler_prevs(f), 2027, 2, [6], {6: 1}) == {6: 25.0}
    assert decks.listar_prevs(tmp_path) == {"seca": {(2027, 2): f}}
    with pytest.raises(ValueError):
        decks.natural_dos_prevs(decks.ler_prevs(f), 2027, 2, [6], {6: 2})


def test_volume_uhe_ida_e_volta(tmp_path):
    f = tmp_path / "a" / "volume_uhe.csv"
    previsao.escrever(f, {1: 96.24, 2: 0.0, 61: 100.0})
    assert f.read_bytes().endswith(b"\r\n1;96.2;1\r\n2;0;1\r\n61;100;1\r\nFIM;;\r\n")
    assert previsao.ler_template(f) == [1, 2, 61]


def test_equivalente_segue_curva_e_divide_subsistemas():
    from prevearm.energia import Energia
    dias = pd.date_range("2025-01-01", periods=1001, freq="h")
    v = pd.DataFrame({1: np.linspace(0, 100, 1001), 2: np.linspace(0, 100, 1001)}, index=dias)
    def parte(u, sub, mx, fr):
        return pd.DataFrame({"usina": u, "sub": sub, "dia": dias, "ear": mx * fr, "earmax": mx})
    x = v[1].values / 100
    # plant 2 is at home in SE and also counts in N, where its energy saturates at 50% volume
    e = Energia(pd.concat([parte(1, "N", 100.0, x), parte(2, "SE", 300.0, x),
                           parte(2, "N", 100.0, np.minimum(2 * x, 1))]), v)
    r = e.percentual(pd.DataFrame({1: [20.0, 100.0], 2: [50.0, 100.0]}))
    assert r.SE.tolist() == pytest.approx([50, 100], abs=1)
    assert r.N.tolist() == pytest.approx([60, 100], abs=1.5)


def test_teto_usa_a_semana_que_termina_no_rv0(tmp_path):
    from types import SimpleNamespace
    from prevearm.previsao import _tetos
    for m, ve in ((1, " 99.0 99.0 99.0 99.0 90.0 80.0"), (2, " 70.0 75.0")):
        d = tmp_path / f"DC2027{m:02d}-sem1"
        d.mkdir()
        (d / "dadger.rv0").write_text(f"VE    6  {ve}\n")
    t = _tetos({"decks": tmp_path}, SimpleNamespace(res=[6, 24]), [(2027, 1)], [])
    assert t[2027, 1][6] == 90 and t[2027, 1][24] == 100


def test_curva_declarada_penultimo_estagio(tmp_path):
    f = tmp_path / "dadger.rv0"
    f.write_text("HV  101   1    7\nLV  101   1      4144.97  41449.68\nLV  101   6     37719.21  37719.21\n"
                 "LV  101   7     35066.43  35066.43\nCV  101   1   275           1     VARM\n"
                 "HV   94   1    7\nLV   94   1                 185.44\nCV   94   1   115           1     VARM\n")
    assert decks.curva_declarada(f, 275) == (37719.21, 37719.21)
    assert decks.curva_declarada(f, 115) == (None, 185.44)
    assert decks.curva_declarada(f, 6) == (None, None)


def test_faixas_ana():
    from prevearm import faixas as fx
    assert [fx.faixa(24, v, 1) for v in (50, 49.9, 20, 19.9)] == ["normal", "atencao", "atencao", "restricao"]
    assert [fx.faixa(47, v, 6) for v in (40, 30, 25, 5)] == ["normal", "atencao", "alerta", "restricao"]
    assert fx.faixa(251, 5, 1) == "atencao" and fx.faixa(251, 5, 7) == "alerta"
    assert fx.limites(6, "atencao", 4)[0] == 500 and fx.limites(6, "atencao", 5)[0] == 846
    assert fx.limites(251, "atencao", 5)[0] == 397 and fx.limites(251, "atencao", 6)[0] == 794
    assert fx.estagio({123: 30, 122: 70, 121: 80, 120: 90}) == 0
    assert fx.estagio({123: 30, 122: 70, 121: 80, 120: 80}) == 1
    assert fx.estagio({123: 30, 122: 10, 121: 5, 120: 20}) == 3


def test_sinalizar_mudanca_e_limite():
    from prevearm.faixas import sinalizar
    t = pd.DataFrame([("a", 2027, m, u, str(u), v) for m, u, v in
                      ((1, 6, 55.0), (1, 17, 14.0), (2, 6, 45.0), (2, 17, 60.0), (3, 6, 15.0), (3, 17, 10.0))],
                     columns=["cenario", "ano", "mes", "usina", "nome", "volume_pct"])
    v = pd.DataFrame([("a", 2027, m, 6, q) for m, q in ((1, 900), (2, 520), (3, 450))],
                     columns=["cenario", "ano", "mes", "usina", "defluente_m3s"])
    r = sinalizar(t, v, lambda u, x, m: {55.0: 1500, 45.0: 500, 15.0: 400}[x]).set_index(["usina", "mes"])
    assert r.mudanca[6].tolist() == ["", "piorou: normal -> atencao", "piorou: atencao -> restricao"]
    assert r.alerta[6].tolist() == ["", "", "acima do maximo"]  # 520 is inside the 5% tolerance of 500
    assert r.faixa[17].tolist() == ["abaixo do piso", "acima do piso", "sem piso"]


def test_vazao_maxima(modelo):
    mod, base = modelo
    nat = base.natural.iloc[[91]]
    mx = pd.DataFrame({6: [300.0]})
    S, F, D, _ = _passo(mod, nat, maximo=mx)
    _, F0, D0, _ = _passo(mod, nat)
    assert D0[6].iloc[0] > 300 and D[6].iloc[0] <= 300 + 1e-6 and F[6].iloc[0] > F0[6].iloc[0]
    # the call from downstream also has to fit in the maximum
    _, F, D, _ = _passo(mod, nat * 0.25, maximo=mx)
    assert D[6].iloc[0] <= 300 + 1e-6
    # full reservoir: the excess is spilled
    _, F, D, _ = _passo(mod, nat * 3, s0=100.0, maximo=mx)
    assert F[6].iloc[0] == pytest.approx(100) and D[6].iloc[0] > 300


def test_maximos_por_faixa_e_planilha(tmp_path):
    from openpyxl import load_workbook
    from prevearm import faixas as fx
    r = fx.maximos(pd.DataFrame({24: [60.0, 40.0], 156: [70.0, 40.0]}), 12, {24: 1003.0, 156: 772.0}, {})
    assert r[24].tolist() == [1003, 140] and r[156].tolist() == [772, 772]
    t = pd.DataFrame([("a", 2027, m, 24, "EMB", v) for m, v in ((1, 60.0), (2, 45.0))],
                     columns=["cenario", "ano", "mes", "usina", "nome", "volume_pct"])
    v = pd.DataFrame([("a", 2027, 1, 24, 100)], columns=["cenario", "ano", "mes", "usina", "defluente_m3s"])
    fx.planilha(fx.sinalizar(t, v, lambda u, x, m: 1003.0), tmp_path / "f.xlsx")
    w = load_workbook(tmp_path / "f.xlsx")["Por usina"]
    assert (w["D5"].value, w["E5"].value) == ("Normal\n60%", "Atenção\n45%")


def test_curva_de_seguranca():
    from importlib.resources import files
    from prevearm import faixas as fx
    c = fx.ler_curvas(files("prevearm") / "curvas_seguranca.csv")
    out = {156: 772.0, 169: 3688.0}
    assert fx.maxima(156, 57, 12, out, c) == 500 and fx.maxima(156, 31, 4, out, c) == 150
    assert fx.maxima(169, 53, 1, out, c, 138) == 1338
    assert fx.maxima(169, 58, 5, out, c, 0) == 800 and fx.maxima(169, 59, 8, out, c, 0) == 1000
    assert fx.maxima(169, 22, 8, out, c, 142) == 942  # below the 800 line Xingo keeps its minimum
    assert fx.maxima(169, 65, 5, out, c, 90) == 3688 and fx.maxima(169, 15, 5, out, c, 0) == 900
    assert fx.ler_acrescimo(files("prevearm") / "curvas_seguranca.csv")[10] == 198
    assert all(v == sorted(v) for v in c.values()) and len(c) == 24


def test_paraiba_segue_a_ordem():
    res = [123, 122, 121, 120]
    rede = Rede(res, {121: 122, 122: 123, 120: 123, 123: 0, 45: 46, 46: 66, 66: 0})
    mod = SimpleNamespace(vu={123: 605.0, 122: 292.0, 121: 2623.0, 120: 794.0}, rede=rede,
                          perda={i: pd.Series(0.0, index=range(1, 13)) for i in res})
    S = pd.DataFrame({123: [60.0, 30.0], 122: [85.0, 70.0], 121: [64.0, 64.0], 120: [100.0, 81.0]})
    inc = pd.DataFrame({i: [10.0, 10.0] for i in res})
    conv = {i: np.full(2, 30 * HM3 * 100 / mod.vu[i]) for i in res}
    sup = {i: np.full(2, 100.0) for i in res}
    F = {i: S[i].values - 5 for i in res}
    D = {i: np.full(2, 100.0) for i in res}
    antes = sum(F[i] * mod.vu[i] for i in res)
    Modelo._ordenar_paraiba(mod, F, D, S, inc, conv, sup, np.array([7, 7]), 70)
    np.testing.assert_allclose(sum(F[i] * mod.vu[i] for i in res), antes)
    assert F[123][0] < 60 and F[121][0] >= 63.9 and F[120][0] == 100  # Funil first
    assert F[120][1] < 81 and F[122][1] <= 70
    entra = sum(inc[i] for i in res).values + sum((S[i].values - F[i]) / conv[i] for i in res)
    np.testing.assert_allclose(D[123], entra)


def test_minimo_xingo():
    conv = {169: np.full(2, 0.8 / 100), 172: np.full(2, 7.0 / 100)}
    S = pd.DataFrame({169: [50.0, 50.0], 172: [40.0, 30.0]})
    F, D = {169: np.array([49.0, 49.0]), 172: np.array([45.0, 25.0])}, {169: np.array([850.0, 850.0]), 172: np.array([740.0, 800.0])}
    Modelo._garantir_xingo(F, D, S, conv, 800.0)
    assert D[172].tolist() == [800, 800] and D[169][0] == 850  # the first case is solved inside Itaparica
    assert F[172][0] == pytest.approx(45 - 60 * 0.07) and F[172][1] == 30
    assert D[169][1] == pytest.approx(850 + 5 / 0.07) and F[169][1] < 49
