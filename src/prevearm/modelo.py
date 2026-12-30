"""Monthly storage model: learned operating policy inside a cascade water balance.

For each reservoir, going downstream, the month is solved as:
  1. inflow = incremental flow + outflow already computed for the reservoirs just upstream;
  2. the operating policy, learned from what ONS actually did, gives the end storage. It is the
     mean of three regressions: storage change from natural flow, storage change from regulated
     flow, and outflow (the balance then gives storage);
  3. the balance returns the outflow, which has to respect the plant's minimum;
Then the minimum outflows of Jupia and Porto Primavera are checked, and what is missing is drawn
from the reservoirs upstream of them.
"""
import numpy as np
import pandas as pd

from .cadastro import JUPIA, POR_MEDIA, PORTO_PRIMAVERA

FAMILIAS = ("natural", "regulada", "defluencia")
HM3 = 0.0864  # m3/s during one day -> hm3


def minimo_pp(cfg, anos, meses):
    """Porto Primavera minimum outflow in force in each past month."""
    ch = np.array(sorted(cfg.pp_hist))
    am = np.asarray(anos) * 100 + np.asarray(meses)
    return np.array([cfg.pp_hist[ch[max(np.searchsorted(ch, x, side="right") - 1, 0)]] for x in am], float)


def sinal_demanda(demanda):
    """Log of the month's net load over the mean of the 12 months before it."""
    x = np.log(demanda.values)
    m = pd.Series(x).rolling(12, min_periods=6).mean().shift(1).values
    return np.nan_to_num(x - m)


class Ridge:
    def __init__(self, x, y, peso, alfa):
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-9
        z = np.c_[np.ones(len(x)), (x - self.mu) / self.sd]
        a = (z * peso[:, None]).T @ z + np.diag([0.0] + [alfa] * x.shape[1])
        self.b = np.linalg.solve(a, (z * peso[:, None]).T @ y)

    def __call__(self, x):
        return self.b[0] + ((x - self.mu) / self.sd) @ self.b[1:]


class Modelo:
    def __init__(self, base, cfg, ate_ano=None):
        """Train with the operating months before January of `ate_ano` (all of them if None)."""
        self.cfg, self.rede, self.vu = cfg, base.rede, base.vu
        self.res = base.res
        ano = base.meses.get_level_values(0).values
        mes = base.meses.get_level_values(1).values
        usa = ano < ate_ano if ate_ano else np.ones(len(ano), bool)
        ref = ate_ano or ano.max() + 1
        nat = base.natural
        self.inc = base.rede.incremental(nat)

        ln = np.log(nat.clip(lower=1))
        self.cl = ln[usa].groupby(mes[usa]).mean()
        self.sd = (ln[usa] - self.cl.reindex(mes[usa]).values).std()
        an = self.anomalia(nat, mes)
        an_ant = an.shift(1).fillna(0)
        dem = sinal_demanda(base.demanda)
        need = self.necessidade(nat[PORTO_PRIMAVERA].values, minimo_pp(cfg, ano, mes))

        s0, s1 = base.s0[self.res], base.s1[self.res]
        reg = pd.DataFrame({
            i: self.inc[i] + sum(base.defl[k] for k in self.rede.mon[i]) for i in self.res
        })
        conv = pd.DataFrame({i: base.dias * HM3 * 100 / self.vu[i] for i in self.res}, index=s0.index)
        # Evaporation, consumptive use and measurement differences that close the balance
        perda = reg - base.defl[self.res] - (s1 - s0) / conv
        self.perda = perda[usa].groupby(mes[usa]).median()
        rec = usa & (ano >= ref - 8)
        self.dmin = base.defl[self.res][rec].quantile(0.03).fillna(0)
        self.dmax = base.defl[self.res][usa].max() * 1.3 + 1

        # ONS cuts the outflow before emptying a reservoir: lowest storage seen so far is the floor
        self.piso = s0[usa].min().fillna(0)

        self.pol = {}
        for i in self.res:
            col = [s0[i], s1[i], reg[i], base.defl[i], nat[i]]
            ok = usa & np.all([c.notna().values for c in col], axis=0)
            if ok.sum() < 24:  # too little history: storage is kept
                continue
            peso = np.exp(-(ref - ano[ok]) / cfg.decaimento)
            dados = dict(
                s=s0[i].values[ok], q=reg[i].values[ok], nat=nat[i].values[ok], an=an[i].values[ok],
                an_ant=an_ant[i].values[ok], conv=conv[i].values[ok], mes=mes[ok], dem=dem[ok], need=need[ok],
            )
            self.pol[i] = {}
            for f in FAMILIAS:
                y = (np.log(np.maximum(base.defl[i].values[ok], 1)) if f == "defluencia"
                     else (s1[i] - s0[i]).values[ok])
                self.pol[i][f] = Ridge(self.atributos(f, **dados), y, peso, cfg.ridge)

        # Plants with only weekly storage: mean of the last 5 years
        d = base.diario[[i for i in POR_MEDIA if i in base.diario]].clip(0, 100)
        self.media = d[(d.index.year < ref) & (d.index.year >= ref - 5)].mean()

    def anomalia(self, nat, mes):
        """Natural flow against the usual for the month, in standard deviations of the log."""
        ln = np.log(nat.clip(lower=1))
        return pd.DataFrame(
            (ln.values - self.cl.reindex(mes).values) / self.sd.values, index=nat.index, columns=nat.columns
        ).clip(-3, 3).fillna(0)

    @staticmethod
    def necessidade(nat_pp, minimo):
        """Share of the Porto Primavera minimum that natural flow does not cover."""
        return np.clip(1 - np.nan_to_num(nat_pp, nan=1e9) / minimo, 0, 1)

    def atributos(self, familia, s, q, nat, an, an_ant, conv, mes, dem, need):
        s = s / 100
        vq = np.minimum(q * conv / 100, 3)
        vn = np.minimum(nat * conv / 100, 3)
        x = [s, s * s, an, np.minimum(an, 0), an_ant, need, need * s]
        x += {"natural": [vn], "regulada": [vq, vn], "defluencia": [np.log(np.maximum(q, 1)), vq]}[familia]
        if self.cfg.usar_demanda:
            x.append(dem)
        w = 2 * np.pi * np.asarray(mes) / 12
        x += [np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)]
        x += [np.sin(w) * s, np.cos(w) * s, np.sin(w) * an, np.cos(w) * an]
        return np.array(x).T

    def passo(self, S, nat, mes, dias, dem, min_pp, an_ant, teto=None, min_jupia=None, alvo=None, maximo=None):
        """Advance one operating month. Each row is an independent case.

        maximo: maximum outflow (m3/s) of some plants. The excess is stored; with no room left, it is spilled.
        alvo: {plant: end storage (%)} for plants that follow a declared curve.
        S: storage (%) at the start; nat: natural flow at the network nodes (m3/s).
        Returns end storage, outflows and the natural flow anomaly (the next month needs it).
        """
        mes, dias = np.broadcast_to(mes, len(S)), np.broadcast_to(dias, len(S)).astype(float)
        dem, min_pp = np.broadcast_to(dem, len(S)), np.broadcast_to(min_pp, len(S)).astype(float)
        an = self.anomalia(nat, mes)
        inc = self.rede.incremental(nat).fillna(0)
        need = self.necessidade(nat[PORTO_PRIMAVERA].values, min_pp)
        D, F, conv, sup = {}, {}, {}, {}
        for i in self.rede.ordem:
            q = np.maximum(inc[i].values + sum(D[k] for k in self.rede.mon[i]), 0)
            if i not in self.res:
                D[i] = q
                continue
            ini = S[i].values.astype(float)
            if i not in self.pol:
                F[i], D[i] = ini, q
                continue
            falta = ~np.isfinite(ini)
            ini = np.where(falta, 50.0, ini)
            c = conv[i] = dias * HM3 * 100 / self.vu[i]
            sup[i] = np.full(len(S), 100.0) if teto is None else np.minimum(teto[i].values, 100.0)
            perda = np.nan_to_num(self.perda[i].reindex(mes).values)
            dados = dict(s=ini, q=q, nat=nat[i].fillna(0).values, an=an[i].values,
                         an_ant=an_ant[i].values, conv=c, mes=mes, dem=dem, need=need)
            est = []
            for f, r in self.pol[i].items():
                y = r(self.atributos(f, **dados))
                if f == "defluencia":
                    y = (q - perda - np.exp(np.clip(y, 0, np.log(self.dmax[i])))) * c
                est.append(np.clip(ini + y, 0, sup[i]))
            fim = np.mean(est, axis=0)
            d = q - perda - (fim - ini) / c
            piso = np.minimum(np.minimum(self.piso[i], ini), sup[i])
            fim = np.clip(fim - np.maximum(self.dmin[i] - d, 0) * c, piso, sup[i])
            # never store more than arrives
            fim = np.minimum(fim, np.maximum(ini + (q - perda) * c, 0))
            if maximo is not None and i in maximo:
                d = q - perda - (fim - ini) / c
                fim = np.maximum(fim, np.minimum(fim + np.maximum(d - maximo[i].values, 0) * c, sup[i]))
            if alvo and i in alvo:  # as close to the curve as the inflow allows
                fim = np.clip(np.minimum(alvo[i], ini + (q - perda - self.cfg.tucurui_min) * c), 0, 100)
            D[i] = np.maximum(q - perda - (fim - ini) / c, 0)
            F[i] = np.where(falta, np.nan, fim)
        self._garantir_minimos(F, D, inc, conv, min_pp, min_jupia, maximo)
        return pd.DataFrame(F, index=S.index)[self.res], pd.DataFrame(D, index=S.index), an

    def _garantir_minimos(self, F, D, inc, conv, min_pp, min_jupia, maximo=None):
        """Draw on the reservoirs upstream when Jupia or Porto Primavera is below its minimum."""
        mj = min_jupia if min_jupia is not None else min_pp * self.cfg.min_jupia / self.cfg.min_pp
        rede, cfg = self.rede, self.cfg
        acima_jup = [i for i in rede.acima_pp if rede._passa(i, JUPIA)]
        # Jupia first: what is released for it also reaches Porto Primavera
        for alvo, minimo, fontes in ((JUPIA, mj, acima_jup), (PORTO_PRIMAVERA, min_pp, rede.acima_pp)):
            deficit = np.maximum(minimo - D[alvo], 0)
            if not (deficit > 0).any():
                continue
            disp = {i: np.nan_to_num(np.maximum(F[i] - cfg.reserva, 0)) / conv[i] for i in fontes if i in conv}
            # what passes through a plant with a maximum outflow has to fit in it
            for k in [k for k in rede.ordem if maximo is not None and k in maximo]:
                passam = [i for i in disp if i == k or rede._passa(i, k)]
                if passam:
                    folga = np.maximum(maximo[k].values - D[k], 0)
                    f = np.minimum(folga / np.maximum(sum(disp[i] for i in passam), 1e-6), 1)
                    disp |= {i: disp[i] * f for i in passam}
            fr = np.minimum(deficit / np.maximum(sum(disp.values()), 1e-6), 1)
            for i, v in disp.items():
                extra = fr * v
                F[i] = F[i] - extra * conv[i]
                k = i
                while k:  # the extra water passes through every node down the river
                    D[k] = D[k] + extra
                    k = rede.jus[k]
