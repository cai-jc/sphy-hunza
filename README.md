# SPHY-Hunza: Glaciated Hydrological Model for the Hunza River Basin

Spatial Processes in HYdrology (SPHY) model configured and calibrated for the Hunza River Basin, Upper Indus Basin (UIB), Pakistan.

## Overview

- **Model**: SPHY 3.0 (FutureWater 2013–2026), enhanced with Hock (1999) radiation-temperature index glacier melt
- **Basin**: Hunza River at Dainyor Bridge (~13,700 km², 15–50% glaciated)
- **Forcing**: TPMFD daily temperature & precipitation (2000–2023), ERA5-Land shortwave radiation
- **Resolution**: 5000 m spatial, daily temporal
- **Calibration**: Differential Evolution (DE) with SCA constraint, 18 parameters
- **Baseline**: **G8 configuration**, KGE = 0.897 (2002–2013 daily)

## Repository Structure

```
sphy-hunza/
├── model/                          # SPHY model core
│   ├── sphy.py                     # Main model (1151 lines)
│   ├── ET.py                       # Evapotranspiration
│   ├── modules/                    # Process modules
│   │   ├── glacier.py              # Glacier melt (Hock 1999 radiation + DDF)
│   │   ├── snow.py                 # Snow accumulation & melt
│   │   ├── routing.py              # Flow routing (kinematic wave)
│   │   ├── groundwater.py          # Groundwater baseflow
│   │   ├── lakes.py                # Lake routing
│   │   ├── reservoirs.py           # Reservoir operations
│   │   ├── advanced_routing.py     # Advanced routing options
│   │   ├── dynamic_veg.py          # Dynamic vegetation
│   │   ├── mmf.py                  # Morgan-Morgan-Finney erosion
│   │   ├── musle.py                # MUSLE erosion
│   │   ├── sediment_transport.py   # Sediment transport
│   │   └── sca_objective.py        # Snow Cover Area objective
│   └── utilities/                  # Helper utilities
│       ├── netcdf2PCraster.py      # NetCDF → PCRaster conversion
│       ├── pedotransfer.py         # Soil pedotransfer functions
│       ├── reporting.py            # Output reporting
│       └── timecalc.py             # Time calculation
├── calibration/                    # Calibration scripts
│   ├── de_consolidated_v1.py       # Unified 17-param DE calibration
│   ├── de_sca_v2_phase1.py         # Phase 1: SCA-constrained DE (snow/glacier)
│   ├── de_sca_v2_phase2.py         # Phase 2: KGE-constrained DE (baseflow/routing)
│   ├── de_flood_v2.py              # Flood-focused DE calibration
│   ├── de_step1_glacier_mb.py      # Glacier mass balance DE (Step 1)
│   ├── sphy_monthly.py             # Monthly model wrapper (SCA-compatible)
│   └── run_sphy_consolidated.py    # Consolidated model runner
├── configs/
│   └── sphy_config_G8.cfg          # G8 baseline configuration
├── LICENSE
├── requirements.txt
└── .gitignore
```

## G8 Baseline Parameters (KGE = 0.897)

| Parameter | Value | Section | Description |
|-----------|-------|---------|-------------|
| DDFS | 9.5 | SNOW | Degree-day factor snow (mm/°C/day) |
| TCrit | -0.42 | SNOW | Critical temperature snow/rain (°C) |
| SnowSC | 0.01 | SNOW | Snow storage coefficient |
| SnowF | 0.1 | SNOW | Snowfall fraction parameter |
| SnowCth | 5.0 | SNOW | Snow cold content threshold |
| DDFG | 6.4 | GLACIER | Degree-day factor glacier ice (mm/°C/day) |
| DDFDG | 4.5 | GLACIER | Degree-day factor debris glacier (mm/°C/day) |
| GlacF | 0.64 | GLACIER | Glacier runoff fraction |
| SRFG | 1.0 | GLACIER | Shortwave radiation factor glacier |
| SRFDG | 0.7 | GLACIER | Shortwave radiation factor debris glacier |
| TT | 1.0 | GLACIER | Threshold temperature for melt (°C) |
| k_cold | 0.16 | GLACIER | Cold content coefficient |
| f_refreeze | 0.3 | GLACIER | Refreeze fraction |
| Trefreeze | -7.0 | SNOW | Refreeze temperature (°C) |
| Tcorr_fact | 2.2 | CLIMATE | Temperature correction factor (°C) |
| alphaGw | 0.0018 | GROUNDW_PARS | Baseflow recession coefficient |
| deltaGw | 5.1 | GROUNDW_PARS | Groundwater delay (days) |
| kx | 0.92 | ROUTING | Routing coefficient |
| K_eff | 1.83 | INFILTRATION | Effective hydraulic conductivity |

## Quick Start

### Prerequisites

- Python 3.8+
- PCRaster 4.x (spatial modeling framework)
- NumPy, pandas, matplotlib, netCDF4, xarray

### Installation

```bash
git clone https://github.com/YOUR_USER/sphy-hunza.git
cd sphy-hunza
pip install -r requirements.txt
```

### Running the Model

```bash
# Run with G8 baseline parameters
python calibration/run_sphy_consolidated.py configs/sphy_config_G8.cfg ./output
```

### Running DE Calibration

```bash
# Phase 1: SCA-constrained snow/glacier calibration
python calibration/de_sca_v2_phase1.py

# Phase 2: KGE-constrained baseflow/routing calibration
python calibration/de_sca_v2_phase2.py

# Unified 17-param DE
python calibration/de_consolidated_v1.py
```

> **Note**: Update paths in calibration scripts (`MODEL_SCRIPT`, `BASE_CONFIG`, `OBS_FILE`) to match your local setup. G8 was calibrated with TPMFD forcing and Dainyor Bridge observations.

## Key Performance

| Metric | Value | Period |
|--------|-------|--------|
| KGE (daily) | 0.897 | 2002–2013 |
| r (Pearson) | 0.910 | — |
| β (bias ratio) | 0.966 | Qsim=296, Qobs=306 m³/s |
| DJF KGE | -0.08 | Winter baseflow |
| MAM KGE | 0.49 | Spring snowmelt onset |
| JJA KGE | 0.62 | Summer glacier melt |
| SON KGE | 0.74 | Autumn recession |

## Version History

- **SPHY 3.0** (FutureWater 2013–2019): Original model with pure degree-day glacier melt
- **Hock radiation** (user, 2025): Added Hock (1999) shortwave radiation term (`GlacMelt_SR = SRFG·(1-α)·SW·CF`)
- **SPHY-master** (2026): Snow module upgrade (sinusoidal degree-hour, cold/warm fractions, TCrit refreeze)
- **G8** (2026-06-11): Current baseline with ColdContent correction, Trefreeze, Tcorr_fact

## License

GNU General Public License v3.0. See [LICENSE](LICENSE).

SPHY is copyright (C) 2013–2026 FutureWater. Model enhancements by Cai Jiacheng.

## Citation

If you use this model in your research, please cite:

```
Cai, J. (2026). SPHY-Hunza: A calibrated hydrological model for the Hunza River Basin.
GitHub repository: https://github.com/YOUR_USER/sphy-hunza
```

## Contact

Cai Jiacheng — 1721075984@qq.com
