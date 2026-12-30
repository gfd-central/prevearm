"""History aggregated by operating month, on a storage scale consistent over time."""
import pickle

import numpy as np
import pandas as pd

from . import ons
from .cadastro import POR_MEDIA, SEM_REGULACAO, Cadastro, Rede
from .calendario import proximo, rv0
from .energia import Energia

# From this date ONS publishes useful volumes on the scale the decks use now
ESCALA_ATUAL = "2024-01-01"


def homogeneizar(cad, i, cota, volume):
    """Useful volume (%) for the whole history, rebuilt from the level.

    The published % changes scale over the years at many plants (new level-volume curves and
    limits), which would look like storage changes. The level does not, so recent data gives the
    level -> % relation and the relation is applied to every level.
    Returns the series and the volume (hm3) of 100%.
    """
    x = pd.Series(cad.volume_da_cota(i, cota.values), index=cota.index)
    grau = 1
    if x.loc[ESCALA_ATUAL:].notna().mean() < 0.5:  # polynomial does not cover the plant's levels
        x, grau = cota, 2
    a, b = x.loc[ESCALA_ATUAL:], volume.loc[ESCALA_ATUAL:]
    ok = a.notna() & b.notna()
    a, b = a[ok], b[ok]
    if len(a) < 100:
        return None, None
    p = np.polyfit(a, b, grau)
    r = b - np.polyval(p, a)
    fica = r.abs() < 4 * max(r.std(), 0.05)
    p = np.polyfit(a[fica], b[fica], grau)
    v = pd.Series(np.polyval(p, x), index=x.index)
    vu = cad.vol_util[i] / p[0] if grau == 1 else cad.vol_util[i]
    return v.where(v.between(-30, 130)), vu


class Base:
    def __init__(self, cfg):
        self.cad = cad = Cadastro(cfg["modelagem"])
        pasta = cfg["cache"] / "ons"
        h = ons.hidrologia(pasta, cfg.ano_inicial)
        self.ear_max, self.sub, partes = ons.ear_reservatorios(pasta, cfg.ano_inicial)
        ult = h["cota"].index.max()

        cand = [
            i for i in h["volume"]
            if cad.vol_util.get(i, 0) > 0 and i not in SEM_REGULACAO
            and (h["tipo"][i] in ("RCU", "RES") or i in POR_MEDIA)
        ]
        vol, self.vu = {}, {}
        for i in cand:
            v, vu = homogeneizar(cad, i, h["cota"][i], h["volume"][i])
            if v is not None:
                vol[i], self.vu[i] = v, vu
        dias = pd.date_range(h["cota"].index.min(), ult)
        # short gaps only, so a plant that was not yet operating stays empty
        self.diario = pd.DataFrame(vol).reindex(dias).interpolate(limit=10, limit_area="inside").ffill(limit=3)
        self.energia = Energia(partes[partes.dia >= ESCALA_ATUAL], self.diario.clip(0, 100))
        self.ear_ons = ons.ear_subsistemas(pasta, cfg.ano_inicial)
        self.res = [i for i in vol if i not in POR_MEDIA]
        self.rede = Rede(self.res, cad.jusante)

        # complete operating months
        t, k = [], proximo(dias[0].year, dias[0].month)
        while rv0(*proximo(*k)) - pd.Timedelta(days=1) <= ult:
            t.append(k)
            k = proximo(*k)
        self.meses = pd.MultiIndex.from_tuples(t, names=["ano", "mes"])
        ini = [rv0(*k) for k in t]
        fim = [rv0(*proximo(*k)) for k in t]
        self.dias = np.array([(b - a).days for a, b in zip(ini, fim)])
        um = pd.Timedelta(days=1)
        foto = lambda ds: self.diario.reindex([d - um for d in ds]).clip(0, 100).set_axis(self.meses)
        self.s0, self.s1 = foto(ini), foto(fim)

        def media(x):
            return pd.DataFrame([x.loc[a:b - um].mean() for a, b in zip(ini, fim)], index=self.meses)

        self.natural = media(h["natural"][self.rede.nos])
        self.defl = media(h["defluente"][self.rede.nos])
        self.demanda = media(ons.demanda_liquida(pasta, cfg.ano_inicial).to_frame("nl")).nl
        self.ultimo_dia = ult

    @classmethod
    def carregar(cls, cfg, refazer=False):
        arq = cfg["cache"] / "base.pkl"
        if arq.exists() and not refazer:
            with open(arq, "rb") as f:
                return pickle.load(f)
        b = cls(cfg)
        with open(arq, "wb") as f:
            pickle.dump(b, f)
        return b
