"""Equivalent storage of each subsystem, following the ONS accounting.

ONS counts the energy of a reservoir in its own subsystem and, for some plants, also in the
subsystem downstream (Tres Marias in the Northeast, Serra da Mesa in the North). The equivalent is

    EAR%(subsystem) = sum of stored energy of all its parts / sum of maximum energy of the parts

The energy of a part is not proportional to volume (head changes, and the downstream part of Serra
da Mesa saturates), so the volume -> energy curve of each part is taken from the ONS data.
"""
import numpy as np
import pandas as pd

GRADE = np.arange(0, 101, 5.0)


class Energia:
    def __init__(self, tabela, volumes):
        """tabela: usina, sub, dia, ear, earmax (MWmonth), recent years; volumes: daily %."""
        self.maximo, self.curva = {}, {}
        for (i, s), g in tabela.groupby(["usina", "sub"]):
            m = g.sort_values("dia").earmax.iloc[-1]
            if i not in volumes or not m > 0:
                continue
            v = volumes[i].reindex(g.dia).values
            fr = (g.ear / m).values
            ok = np.isfinite(v) & np.isfinite(fr)
            v, fr = v[ok], fr[ok]
            y = np.array([np.median(fr[abs(v - x) <= 2.5]) if (abs(v - x) <= 2.5).sum() >= 5 else np.nan for x in GRADE])
            y[0], y[-1] = 0.0, 1.0
            t = np.isfinite(y)
            self.maximo[i, s] = m
            self.curva[i, s] = np.clip(np.maximum.accumulate(np.interp(GRADE, GRADE[t], y[t])), 0, None)
        self.subs = sorted({s for _, s in self.maximo})

    def partes(self, sub):
        return {i: m for (i, s), m in self.maximo.items() if s == sub}

    def percentual(self, volumes):
        """Volumes (rows = cases, columns = plants, %) -> equivalent storage (%) of each subsystem."""
        r = {}
        for s in self.subs:
            p = {i: m for i, m in self.partes(s).items() if i in volumes}
            e = sum(m * np.interp(volumes[i].values.astype(float), GRADE, self.curva[i, s]) for i, m in p.items())
            r[s] = e / sum(p.values()) * 100
        return pd.DataFrame(r, index=volumes.index)
