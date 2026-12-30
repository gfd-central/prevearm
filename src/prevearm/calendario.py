"""Operating months: from the Saturday of RV0 to the day before the next RV0."""
import pandas as pd


def rv0(ano, mes):
    """Saturday that starts the first operating week with days of the month."""
    d = pd.Timestamp(ano, mes, 1)
    return d - pd.Timedelta(days=(d.dayofweek - 5) % 7)


def proximo(ano, mes):
    return (ano + 1, 1) if mes == 12 else (ano, mes + 1)


def semanas(ano, mes):
    """Operating weeks in the month (4 or 5)."""
    return (rv0(*proximo(ano, mes)) - rv0(ano, mes)).days // 7


def conferir(arquivo):
    """Months where the user's calendar file disagrees with the rule.

    The first month of the file is skipped: it may be cut at the first day of the file.
    """
    d = pd.read_csv(arquivo, parse_dates=["dia"])
    ini = d[d.rv == 0].groupby(["ano", "mes"]).dia.min().iloc[1:]
    return [(k, v.date()) for k, v in ini.items() if v != rv0(*k)]
