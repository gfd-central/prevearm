"""Reading of prevs, DECOMP (dadger) and NEWAVE (sistema.dat, modif.dat) files."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .calendario import semanas

RE_PREVS = re.compile(r"^(\d{4})(\d{2})-prevs-(.+)\.rv\d$", re.I)


def ler_prevs(arquivo):
    """Weekly natural flow (m3/s), rows = posto, columns = operating weeks 1..6."""
    linhas = [l.split() for l in Path(arquivo).read_text(encoding="latin1").splitlines() if l.strip()]
    ruim = [l for l in linhas if len(l) != 8]
    if ruim:
        raise ValueError(f"{arquivo}: expected 8 columns, found {ruim[0]}")
    a = np.array(linhas, float)
    return pd.DataFrame(a[:, 2:], index=a[:, 1].astype(int), columns=range(1, 7))


def listar_prevs(pasta):
    """{scenario: {(year, month): file}}"""
    r = {}
    for f in sorted(Path(pasta).iterdir()):
        m = RE_PREVS.match(f.name)
        if m:
            r.setdefault(m[3], {})[int(m[1]), int(m[2])] = f
    if not r:
        raise SystemExit(f"no AAAAMM-prevs-CENARIO.rv0 file in {pasta}")
    return r


def natural_dos_prevs(prevs, ano, mes, nos, posto):
    """Mean natural flow of the operating month at each network node."""
    falta = [i for i in nos if posto[i] not in prevs.index]
    if falta:
        raise ValueError(f"prevs has no posto for plants {falta}")
    q = prevs[list(range(1, semanas(ano, mes) + 1))].mean(axis=1)
    return {i: q[posto[i]] for i in nos}


def achar(pasta, *nomes):
    """File in the folder, whatever the letter case of its name."""
    if not Path(pasta).is_dir():
        return None
    alvo = {n.lower() for n in nomes}
    return next((f for f in sorted(Path(pasta).iterdir()) if f.name.lower() in alvo), None)


def pasta_deck(decks, prefixo, ano, mes):
    p = f"{prefixo}{ano}{mes:02d}".lower()
    if not Path(decks).is_dir():
        raise SystemExit(f"decks folder not found: {decks}")
    return next((d for d in sorted(Path(decks).iterdir()) if d.is_dir() and d.name.lower().startswith(p)), None)


def volumes_iniciais(dadger):
    """UH records of the dadger: {plant: initial useful volume %}."""
    r = {}
    for l in Path(dadger).read_text(encoding="latin1").splitlines():
        if l.startswith("UH "):
            v = l[14:25].strip()
            if v:
                r[int(l[3:8])] = float(v)
    return r


def volumes_espera(dadger):
    """VE records: {plant: [cap % of each stage]}. Fields have 5 columns, sometimes glued."""
    r = {}
    for l in Path(dadger).read_text(encoding="latin1").splitlines():
        if l.startswith("VE "):
            c = l[9:].rstrip()
            r[int(l[3:8])] = [float(c[k:k + 5]) for k in range(0, len(c), 5) if c[k:k + 5].strip()]
    return r


def curva_declarada(dadger, usina):
    """Volume limits (hm3, lower and upper) of a plant's own HV in the next-to-last stage.

    That stage is the week of the next month's RV0. Lower = upper means a declared curve (Tucurui).
    """
    hv, lv, dono = {}, {}, {}
    for l in Path(dadger).read_text(encoding="latin1").splitlines():
        t = l[:2]
        if t not in ("HV", "LV", "CV") or l[2:3] != " ":
            continue
        k, e = int(l[4:7]), int(l[9:11])
        if t == "HV":
            hv[k] = int(l[14:16])
        elif t == "LV":
            lv.setdefault(k, {})[e] = [float(x) if x.strip() else None for x in (l[14:24], l[24:34])]
        else:
            dono.setdefault(k, set()).add((int(l[14:17]), l[34:].split()[0] if l[34:].split() else ""))
    for k, d in dono.items():
        if d == {(usina, "VARM")}:
            v = [lv[k][e] for e in sorted(lv.get(k, {})) if e <= hv[k] - 1]  # a limit holds until the next one
            return tuple(v[-1]) if v else (None, None)
    return None, None


def volume_maximo(modif, ano, mes):
    """VMAXT records in % valid in the month: {plant: cap}."""
    r, u = {}, None
    for l in Path(modif).read_text(encoding="latin1").splitlines():
        t = l.split()
        if len(t) >= 2 and t[0].upper() == "USINA":
            u = int(t[1])
        elif len(t) >= 5 and t[0].upper() == "VMAXT" and "%" in t[4]:
            if (int(t[2]), int(t[1])) == (ano, mes):
                r[u] = float(t[3])
    return r


def demanda_liquida(sistema, ano, mes):
    """Load minus centralised wind and solar of the four subsystems (MWmed) from sistema.dat.

    Distributed generation is left out on both sides: the market in this file is already net of it.
    """
    total, bloco, sec, achou = 0.0, "", None, 0
    for l in Path(sistema).read_text(encoding="latin1").splitlines():
        u = l.upper()
        if "MERCADO DE ENERGIA" in u:
            sec = "carga"
        elif "NAO SIMULADAS" in u or "NÃO SIMULADAS" in u:
            sec = "geracao"
        elif sec and l.strip() == "999":
            sec = None
        elif sec and "XXX" not in u:
            if re.match(r"^\d{4}\s", l):
                if int(l[:4]) == ano:
                    v = float(l[7 + 8 * (mes - 1):15 + 8 * (mes - 1)].strip() or 0)
                    if sec == "carga":
                        total, achou = total + v, achou + 1
                    elif bloco in ("EOL", "UFV"):
                        total -= v
            elif not l.startswith("POS") and l.strip():
                bloco = " ".join(u.split()[2:])
    return total if achou else None
