# CO₂/DES Reaction Kinetics Fitting Tools

Python tools for fitting reaction kinetics in CO₂/deep eutectic solvent (DES) systems, developed as part of the doctoral thesis:

> **Effect of Carbon Dioxide Addition on Extraction and Solid Acid Catalysis in Choline Chloride Based Deep Eutectic Solvents**
> Dou Yiheng, 2026

---

## What This Repo Contains

Two independent fitting scripts for two different reaction systems studied in the thesis:

| Script | Reaction System | Model |
|--------|----------------|-------|
| `crocin_extraction_kinetics.py` | Extraction of crocin I from gardenia fruits using CO₂/DES | Biexponential washing-diffusion model |
| `fructose_dehydration_kinetics.py` | Fructose dehydration to 5-HMF using CO₂/DES with solid acid catalyst | Coupled ODE system (first/second order combinations) |

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run with built-in example data
cd scripts/
python crocin_extraction_kinetics.py
python fructose_dehydration_kinetics.py

# 3. Run with your own data
python crocin_extraction_kinetics.py --data my_extraction_data.csv
python fructose_dehydration_kinetics.py --data my_reaction_data.csv
```

---

## Script 1: Crocin I Extraction Kinetics

### Model

The extraction process is modeled as two sequential stages (washing + diffusion):

```
c(t) = cw * (1 - exp(-kw * t)) + cd * (1 - exp(-kd * t))
```

| Parameter | Meaning |
|-----------|---------|
| `cw` | Extractable yield of the washing fraction (mg/g) |
| `kw` | Rate constant of the washing stage (1/min) |
| `cd` | Extractable yield of the diffusion fraction (mg/g) |
| `kd` | Rate constant of the diffusion stage (1/min) |

### Input Data Format

CSV file with two columns:

```csv
time_min,crocin_yield_mg_per_g
1,81.90
5,126.82
15,137.74
...
```

### Example Output

```
=======================================================
  Washing-Diffusion Model Fitting Results
=======================================================
  cw (washing yield)      = 128.45 +/- 3.21 mg/g
  kw (washing rate)       = 0.352100 +/- 0.028410 1/min
  cd (diffusion yield)    = 23.18 +/- 2.87 mg/g
  kd (diffusion rate)     = 0.021340 +/- 0.004120 1/min
  Total asymptotic yield  = 151.63 mg/g
  R²                      = 0.998234
=======================================================
```

---

## Script 2: Fructose Dehydration to HMF Kinetics

### Reaction Network

```
Fructose (A) --k1--> HMF (B)
Fructose (A) --k2--> Humins (C)
HMF      (B) --k3--> Humins (C)
```

- `k1`: first-order in A (fructose → HMF)
- `k2`: nth-order in A (fructose → humins), n = 1 or 2
- `k3`: mth-order in B (HMF → humins), m = 1 or 2

Four reaction order combinations can be tested:

| Combination | `order_fru` | `order_hmf` |
|-------------|-------------|-------------|
| Both first-order | 1 | 1 |
| Both second-order | 2 | 2 |
| Fru: 1st, HMF: 2nd | 1 | 2 |
| Fru: 2nd, HMF: 1st | 2 | 1 |

### Input Data Format

CSV file with three columns:

```csv
time_min,fructose_conversion_pct,hmf_yield_pct
0,0.00,0.00
1,5.04,1.91
5,20.99,9.15
...
```

### Command-Line Options

```bash
python fructose_dehydration_kinetics.py \
    --data my_data.csv \
    --order-fru 2 \
    --order-hmf 2 \
    --max-attempts 300 \
    --min-r2 0.90 \
    --output-dir results/
```

| Option | Default | Description |
|--------|---------|-------------|
| `--data` | built-in example | Path to input CSV file |
| `--order-fru` | 2 | Reaction order for fructose → humins |
| `--order-hmf` | 2 | Reaction order for HMF → humins |
| `--max-attempts` | 200 | Max random restarts for optimization |
| `--min-r2` | 0.8 | Minimum acceptable average R² |
| `--output-dir` | `.` | Output directory for results |
| `--no-plot` | false | Skip interactive plot window |

---

## Dependencies

- Python ≥ 3.8
- numpy ≥ 1.20
- pandas ≥ 1.3
- matplotlib ≥ 3.4
- scipy ≥ 1.7

---

## Citing This Work

If you use these tools in your research, please cite:

> Dou, Y.; Oshima, Y.; Akizuki, M.
> Effect of Carbon Dioxide Addition on Extraction and Solid Acid Catalysis in Choline Chloride Based Deep Eutectic Solvents.
> Doctoral Thesis, The University of Tokyo, 2026.

---

## License

MIT License. See [LICENSE](LICENSE) for details.
