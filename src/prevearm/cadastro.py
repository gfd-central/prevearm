"""Plant register and cascade, from the modelling workbook."""
import numpy as np
import pandas as pd

JUPIA, PORTO_PRIMAVERA, ITAIPU, JORDAO = 45, 46, 66, 73
TUCURUI, ITAPARICA, FUNIL, SANTA_CECILIA = 275, 172, 123, 125
# Useful volume fixed by the decks (minimum = maximum) or with no monthly storage meaning
SEM_REGULACAO = {107, 135, 311}
# Weekly or daily storage only: forecast as the recent mean
POR_MEDIA = [ITAIPU, JORDAO]


class Cadastro:
    def __init__(self, arquivo):
        u = pd.read_excel(arquivo, sheet_name="Modelagem UHEs")
        self.uhe = u[u.Usina.notna()].set_index("CodUsina")
        c = pd.read_excel(arquivo, sheet_name="Modelagem cascata UHEs").drop_duplicates("usina_id")
        self.jusante = c.set_index("usina_id").usina_jusante_id.astype(int).to_dict()
        self.nome = self.uhe.Usina.str.strip()
        self.posto = self.uhe.Posto.astype(int)
        # Maximum licensed outflow of the plant (m3/s)
        self.outorga = self.uhe["engolimento-max"].astype(float)
        self.vol_util = self.uhe["Vol.Máx.(hm3)"] - self.uhe["Vol.min.(hm3)"]

    def volume_da_cota(self, i, cota):
        """Useful volume (%) for a level, by the level-volume polynomial of the register."""
        r = self.uhe.loc[i]
        a, b = r["Vol.min.(hm3)"], r["Vol.Máx.(hm3)"]
        v = np.linspace(max(a - 1.2 * (b - a), 0), b + 0.6 * (b - a), 6000)
        h = np.polyval([r[f"PCV({k})"] for k in range(4, -1, -1)], v)
        ok = np.maximum.accumulate(h) == h
        vol = np.interp(cota, h[ok], v[ok], left=np.nan, right=np.nan)
        return (vol - a) / (b - a) * 100


class Rede:
    """Cascade reduced to the forecast reservoirs plus Jupia, Porto Primavera and Itaipu."""

    def __init__(self, reservatorios, jusante):
        self.res = list(reservatorios)
        self.nos = self.res + [JUPIA, PORTO_PRIMAVERA, ITAIPU]
        conj = set(self.nos)

        def prox(i):
            vistos, j = {i}, jusante.get(i, 0)
            while j and j not in conj:
                if j in vistos:
                    raise ValueError(f"loop in the cascade at plant {j}")
                vistos.add(j)
                j = jusante.get(j, 0)
            return j

        self.jus = {i: prox(i) for i in self.nos}
        self.mon = {i: [k for k in self.nos if self.jus[k] == i] for i in self.nos}
        self.ordem = []

        def visita(i):
            if i not in self.ordem:
                for k in self.mon[i]:
                    visita(k)
                self.ordem.append(i)

        for i in self.nos:
            visita(i)
        self.acima_pp = [i for i in self.res if self._passa(i, PORTO_PRIMAVERA)]

    def _passa(self, i, alvo):
        while self.jus[i]:
            i = self.jus[i]
            if i == alvo:
                return True
        return False

    def incremental(self, natural):
        """Incremental flow between nodes = natural flow minus that of the nodes just upstream."""
        return pd.DataFrame({i: natural[i] - sum(natural[k] for k in self.mon[i]) for i in self.nos})
