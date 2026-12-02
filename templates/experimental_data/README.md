# Experimental data: template

A template for the experimental-data folder that `spinlabs` reads (`spinlabs.experimental`). Copy this folder to
`experimental_data/` in your working directory (or next to your packages, or choose it in the GUI with
*Folder…*), rename `DEFECT/` to a defect name as the packages use it (`NV`, `DiV`, `V_Si`, …) and replace the
placeholder files with your data. All values here are placeholders.

```
experimental_data/
    <defect>/
        <Author>_<year>.csv   one per source: digitized series (WebPlotDigitizer CSV export)
        D.json                optional: the measured D for `spinlabs table defects`
```

## `<Author>_<year>.csv`

The file name is the source. An optional first line is the citation as the legend shows it; then one unit row
(one x and one y unit for every series, or one pair per series), one row of series names (each over its X and Y
column), one row of column roles and the data. Shorter series leave their cells empty; rows may be unsorted.

- A series named `omega` (or `Ω`) is the |0⟩ ↔ |±1⟩ rate and `gamma` (or `γ`) the |+1⟩ ↔ |−1⟩ rate; a source with
  both also gets T1 computed from them.
- Any other name is a relaxation series: T1 (a time unit) or 1/T1 (a rate unit) of a polarized state.
- Units: `K`; `s`, `ms`, `us` (`µs`), `ns`; `Hz` (`1/s`, `s^-1`), `kHz`, `MHz` (a T1 and a 1/T1 compare, since time
  and rate invert).

`DEFECT/Author_2000.csv` is a relaxation source with two series, `DEFECT/Author_2001.csv` a rates source.

## `D.json`

`{"d_mhz": "<value>", "cite": "<BibTeX key>"}`: the measured zero-field splitting D in MHz, written with the
precision the source gives, and its citation. `spinlabs table defects` shows it in the D_experiment column
(`--experiment-dir` points at a folder elsewhere); a defect without one shows ---.
