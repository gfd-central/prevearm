import tomllib
from pathlib import Path


class Config:
    """Settings from a TOML file. Relative paths are relative to that file."""

    def __init__(self, arquivo="config.toml"):
        arquivo = Path(arquivo)
        if not arquivo.exists():
            raise SystemExit(f"{arquivo} not found: copy config.example.toml to config.toml and edit it")
        with open(arquivo, "rb") as f:
            d = tomllib.load(f)
        raiz = arquivo.resolve().parent
        self.caminhos = {k: (raiz / v) for k, v in d["caminhos"].items()}
        self.caminhos.setdefault("curvas_seguranca", Path(__file__).parent / "curvas_seguranca.csv")
        self.ano_inicial = d.get("historico", {}).get("ano_inicial", 2010)
        m = d.get("modelo", {})
        self.decaimento = m.get("decaimento_anos", 3.0)
        self.ridge = m.get("ridge", 10.0)
        self.usar_demanda = m.get("usar_demanda", True)
        r = d.get("restricoes", {})
        self.min_jupia = r.get("jupia", 3300)
        self.min_pp = r.get("porto_primavera", 3900)
        self.reserva = r.get("volume_reserva_pct", 10)
        self.tucurui_min = r.get("tucurui_vazao_minima", 2000)
        self.tucurui_vu = r.get("tucurui_vol_util_hm3", 41449.68)
        self.pp_hist = {int(k): v for k, v in r.get("porto_primavera_historico", {}).items()}
        if not self.pp_hist:
            self.pp_hist = {0: self.min_pp}

    def __getitem__(self, k):
        return self.caminhos[k]
