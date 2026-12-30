"""Download and reading of the ONS open data (https://dados.ons.org.br)."""
import datetime as dt
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

URL = "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset"
ANUAIS = {
    "DADOS_HIDROLOGICOS_RES": "dados_hidrologicos_di",
    "BALANCO_ENERGIA_SUBSISTEMA": "balanco_energia_subsistema_ho",
    "EAR_DIARIO_RESERVATORIOS": "ear_reservatorio_di",
}


def baixar(pasta, ano_inicial=2010, atualizar=True):
    """Fetch what is missing. The current and previous year are fetched again if `atualizar`."""
    pasta.mkdir(parents=True, exist_ok=True)
    hoje = dt.date.today().year
    tarefas = [
        (f"{URL}/{d}/{n}_{a}.parquet", pasta / f"{n}_{a}.parquet", a)
        for n, d in ANUAIS.items()
        for a in range(ano_inicial, hoje + 1)
    ]

    def um(t):
        url, destino, ano = t
        if destino.exists() and not (atualizar and ano >= hoje - 1):
            return
        r = requests.get(url, timeout=300)
        if r.status_code == 404 and ano == hoje:  # first days of January
            return
        r.raise_for_status()
        tmp = destino.with_suffix(".tmp")
        tmp.write_bytes(r.content)
        tmp.replace(destino)

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(um, tarefas))


def _ler(pasta, nome, ano_inicial):
    arqs = [a for a in sorted(pasta.glob(f"{nome}_*.parquet")) if int(a.stem[-4:]) >= ano_inicial]
    if not arqs:
        raise SystemExit(f"no {nome} files in {pasta}: run `prevearm baixar` first")
    d = pd.concat([pd.read_parquet(a) for a in arqs], ignore_index=True)
    for c in d.columns:
        if c.startswith(("val_", "ear_max")):
            d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    return d


def hidrologia(pasta, ano_inicial):
    """Daily level, useful volume, natural flow and outflow, one column per plant code."""
    d = _ler(pasta, "DADOS_HIDROLOGICOS_RES", ano_inicial)
    # Two side structures share a code with another plant
    d = d[d.cod_usina.notna() & ~d.nom_reservatorio.str.contains("VIGARIO|SANTONIO", na=False)].copy()
    d["cod_usina"] = d.cod_usina.astype(int)
    d["dia"] = pd.to_datetime(d.din_instante)
    d = d.drop_duplicates(["cod_usina", "dia"], keep="last")
    p = lambda c: d.pivot(index="dia", columns="cod_usina", values=c)
    return dict(
        cota=p("val_nivelmontante"), volume=p("val_volumeutilcon"),
        natural=p("val_vazaonatural"), defluente=p("val_vazaodefluente"),
        tipo=d.groupby("cod_usina").tip_reservatorio.last().str.strip(),
    )


def demanda_liquida(pasta, ano_inicial):
    """Daily SIN load minus wind and solar (MWmed)."""
    b = _ler(pasta, "BALANCO_ENERGIA_SUBSISTEMA", ano_inicial)
    b = b[b.id_subsistema.str.strip() == "SIN"]
    v = b.val_carga - b.val_gereolica.fillna(0) - b.val_gersolar.fillna(0)
    return v.groupby(pd.to_datetime(b.din_instante).dt.normalize()).mean()


def ear_maxima(pasta, ano_inicial):
    """Latest maximum stored energy (MWmonth) and subsystem of each reservoir."""
    e = _ler(pasta, "EAR_DIARIO_RESERVATORIOS", ano_inicial)
    g = e.sort_values("ear_data").groupby("cod_resplanejamento")
    return g.ear_maxima_total_mwmes.last(), g.id_subsistema.last().str.strip()
