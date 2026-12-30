# prevearm

Forecasts the storage of each hydro plant of the Brazilian system at the start of every operating
month (the Saturday of RV0) and writes it as `volume_uhe.csv`, ready to feed chained NEWAVE/DECOMP runs.

The chained models carry storage forward with their own dispatch. Here storage follows what ONS has
actually done in similar conditions, given a natural flow scenario.

## Use

```
pip install -e .
copy config.example.toml config.toml     (then set the folders)

prevearm baixar      download or update the ONS history (run it before each new study)
prevearm backtest    measure the errors on past years; also feeds the p10/p90 columns
prevearm prever      write the files
```

Output in the `saida` folder:

| File | Content |
|---|---|
| `<scenario>/<AAAAMM>/volume_uhe.csv` | One file per month, for the NEWAVE and DECOMP decks of that month |
| `resumo_volumes.csv` | All scenarios together, with an 80% band from the backtest errors |
| `resumo_vazoes.csv` | Natural flow and forecast outflow of each reservoir, Jupiá, Porto Primavera and Itaipu |
| `resumo_ear.csv` | Equivalent storage of each subsystem, with the ONS accounting |
| `flags_ana.csv` | Operating range of the plants with an ANA resolution, changes of range and outflow limits |
| `faixas_ana.xlsx` | Coloured table of the ranges by month, plant and scenario |

## Inputs

* **ONS open data**, downloaded by the program: hydraulic operation, energy balance, stored energy.
* **Modelling workbook**: tabs `Modelagem cascata UHEs` and `Modelagem UHEs`.
* **prevs**: `AAAAMM-prevs-SCENARIO.rv0`, weekly natural flow by posto. Only the weeks that belong to the
  operating month are used. Incremental flows are rebuilt from the cascade.
* **Decks**: `UH` of the first DECOMP deck (start storage), `VE` of the dadger (flood control caps, using
  the week that ends on the eve of the next RV0), `VMAXT` of `modif.dat` for plants with no `VE`, `HV 101` (Tucuruí curve), `sistema.dat` (load, wind, solar).

## Method

1. **One storage scale for the whole history.** The useful volume published by ONS changed scale at many
   plants. It is rebuilt from the reservoir level with the current relation.
2. **Operating policy.** For each reservoir, ridge regressions learn how storage and outflow respond to
   storage, natural flow, regulated inflow, season, net load and how much of the Porto Primavera minimum is
   not covered by natural flow. Recent years weigh more: the last three
   carry 63% of the weight (`decaimento_anos`), because renewables and distributed solar changed how the
   plants run. A direct signal of renewable share was tested and made the errors larger.
3. **Cascade water balance.** Reservoirs are solved from upstream to downstream, month by month, so the
   outflow of one is the inflow of the next. Storage stays between the lowest level seen and the cap.
4. **Jupiá and Porto Primavera minimums.** If the outflow is below the minimum, the missing water is drawn
   from all the reservoirs upstream, in proportion to what each has available.

5. **Tucuruí.** When the deck declares its curve (`LV 101` with equal limits), storage at the next RV0 is the
   value of the next-to-last stage, in hm³ over 41,449.68. It falls short of the curve only if the inflow cannot
   support it with the outflow at 2,000 m³/s; the program warns when that happens.

6. **São Francisco.** In the attention range the outflow of Três Marias and Sobradinho is limited by the ONS
   security curves (`curvas_seguranca`). The package brings the 2026/2027 ones (NT-ONS
   DOP 0103/2026); months after November 2027 reuse the row of the same month, so point the config to a new file
   when the next cycle comes out. The outflow is the one of the first line above the storage, as in the example of
   the GT RH note. The Sobradinho curve is given at Xingó, so the extra outflow of the note (91 to 198 m³/s)
   is added. Xingó keeps its minimum (1,100, 800 or 700 m³/s by the range of
   Sobradinho) and Itaparica its 30%.
7. **Paraíba do Sul.** From April to November the storage of the four reservoirs together comes from the policy,
   and the split follows the order of Joint Resolution 1382/2015: Funil, Santa Branca, Paraibuna, Jaguari, each
   down to the minimum of the stage before the next stage starts. Funil releases what Santa Cecília needs to reach
   190 m³/s. Against the policy alone, in the 2018 to 2026 backtest at 12 months, the error falls at Funil (13.9 to
   11.5 points) and Paraibuna (10.9 to 9.7) and rises at Jaguari (12.5 to 18.3) and Santa Branca (12.4 to 13.0).

## ANA operating ranges

`flags_ana.csv` has one row per scenario, month and plant: range at the start of the month (`faixa`), whether it
got better or worse since the month before (`mudanca`), the range at the p10 and p90 of storage, the outflow
limits of the range and an `alerta` when the forecast outflow breaks them by more than the 5% tolerance.

The forecast respects the maximum outflow. In attention or worse it is the number of the resolution. In normal,
or when the resolution gives no number, it is the licensed maximum (`engolimento-max` in the plant tab of the
workbook). The excess is stored; once the reservoir reaches its flood control cap the rest is spilled, and the
flag says `vertimento`. Water drawn for the Jupiá and Porto Primavera minimums also has to fit in the maximum.

| System | Resolution | Plants |
|---|---|---|
| Paraíba do Sul | Joint 1382/2015 | Funil, Santa Branca, Paraibuna, Jaguari: depletion stages 1 to 3, since it has no named ranges |
| Paranaíba | 194/2024 | Emborcação, Itumbiara; 15% floor at São Simão |
| Grande | 193/2024 | Furnas, M. de Moraes; 15% floor at Marimbondo and Água Vermelha |
| Paranapanema | 132/2022 | Jurumirim (A.A. Laydner), Chavantes, Capivara: four ranges |
| São Francisco | 2081/2017 | Três Marias, Sobradinho; 30% floor at Itaparica |
| Tocantins | 70/2021 | Serra da Mesa |

* The resolutions look at the first day of the month (every week in the Paranapanema); the flag uses the eve of RV0.
* Stage 3 minimums are the ones of Resolution 1382/2015. The lower ones a 2026 joint notice allows until
  1 December 2027 depend on triggers and are not used.

## Accuracy

Backtest with starts in every month from 2018 to 2026, each year trained only on the years before it.
Observed flows and load are used, so this is the error of the operation, not of the flow forecast.
Mean absolute error in percentage points.

**Equivalent storage of each subsystem** (`cache/backtest_subsistemas.csv`):

| Months ahead | SE | NE | S | N |
|---|---|---|---|---|
| 1 | 1.1 | 1.8 | 5.8 | 2.9 |
| 3 | 2.4 | 3.8 | 8.9 | 4.1 |
| 6 | 3.5 | 5.5 | 9.6 | 4.4 |
| 12 | 4.6 | 7.7 | 9.9 | 4.4 |

The equivalent is stored energy over maximum energy, with the ONS accounting: Três Marias also counts in
the Northeast, Serra da Mesa in the North, and so on. The volume to energy curve of each part comes from
the ONS data since 2024. With observed volumes it matches the percentage published by ONS within 1 point
in 2024 to 2026. Before 2024 ONS published on another scale, so both sides of the backtest use the current one.

**Plant by plant**, mean of the error of each reservoir weighted by its maximum energy. Errors of
different plants do not cancel here, so it is larger than the subsystem error:

| Months ahead | Model | Average of the month | Storage unchanged |
|---|---|---|---|
| 1 | 3.4 | 18.3 | 6.4 |
| 3 | 6.3 | 18.4 | 15.6 |
| 6 | 8.2 | 18.6 | 21.8 |
| 12 | 9.9 | 19.2 | 17.0 |

The model settings were chosen looking at these same years, so expect slightly larger errors in use.

## Limits to know

* The past Porto Primavera minimums in the config follow published acts from March 2021 on. Before that
  they are assumed from observed outflows.
* In the 2022 to 2026 starts, the model still releases a little more water than ONS did, so Southeast
  storage tends to come out low (about 2 points at 12 months).
* Itaipu and Jordão have only weekly storage and get their recent mean. Small reservoirs with daily or
  weekly swings (Garibaldi, Retiro Baixo, Peixe Angical, Capim Branco 1) are close to unpredictable.
* Load, wind and solar enter as a seasonal shape inside the deck. A uniform change of load in every month
  does not change the result.
* Plants with 0 useful volume in the deck and run-of-river plants are written as 0.

## Tests

`pip install -e .[dev]` and `pytest`.
