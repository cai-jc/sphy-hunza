#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SPHY Two-Stage DE Calibration — Phase 2: Full Parameter Tuning
==============================================================
17-parameter DE calibration with alphaGw/deltaGw soft-locked from Phase 1.

Two-stage design (Lutz 2016, He et al. 2014, Fenicia et al. 2007):
  Phase 1 (de_consolidated_phase1_winter.py):
    - 2 params: alphaGw, deltaGw
    - Objective: minimize |β_DJF - 1| (winter flow = baseflow only)
    - DJF has near-zero snow/glacier melt → isolates groundwater signal

  Phase 2 (this script):
    - 17 params, alphaGw/deltaGw soft-locked to ±30% of Phase 1 values
    - Composite objective: -KGE + w_peak×|β_AMS-1| + w_sca×SCA_RMSE/100
    - SCA and PeakBias serve as regularizers; KGE is primary driver

Composite objective rationale (Mizukami 2019, Araya et al. 2023):
  obj = -KGE + w_peak × |β_AMS - 1| + w_sca × SCA_RMSE/100
  - -KGE: primary driver, covers timing (r), variability (α), bias (β)
  - PeakBias: |β_AMS - 1| penalizes systematic peak flow error
  - SCA: soft regularizer preventing physically impossible snow/ice params

Model: consolidated 3.1.1 + Hock radiation + ColdContent + Trefreeze
       (D:/claude/projects/sphy/model/sphy.py)
Data:  TPMFD Tmean (2000-2019) + ERA5 Precip (1960-2022), Tcorr=0
Obs:   Dainyor Bridge daily, 1966-2013. Gap: 2005-2007 (all zeros).
Cal:   2009 spinup → 2010-2012 (3yr). Validation: 2001-2004 (5yr gap).
"""
import os, sys, time, json, uuid, configparser, subprocess, tempfile, shutil
import numpy as np
import pandas as pd
from datetime import datetime
from scipy.optimize import differential_evolution

# ══════════════════════════════════════════════════════════════
# Paths
# ══════════════════════════════════════════════════════════════

MODEL_SCRIPT = r"D:\claude\projects\sphy\calibration\run_sphy_consolidated.py"
BASE_CONFIG  = r"D:\claude\projects\sphy\calibration\sphy-claude-calibration\sphy_config_tpmfd.cfg"
OBS_FILE     = r"D:\sphy\sphy3.0\SPHY-3.0\4_UIB Data.xlsx"
OUTPUT_DIR   = r"D:\o\de_consolidated_v1"

# ── MODIS SCA climatology (2000-2009, 5 elevation bands, 12 months) ──
MODIS_SCA_CLIM = np.array([
    [17.1, 14.2,  8.9,  4.8,  1.1,  0.3,  0.0,  0.0,  0.2,  0.7,  2.3,  8.8],
    [55.4, 55.2, 43.1, 32.4, 13.5,  5.0,  1.1,  0.7,  3.0,  6.6, 15.3, 38.9],
    [83.8, 86.8, 85.0, 81.0, 61.0, 40.2, 16.7, 10.0, 26.5, 46.6, 58.4, 75.9],
    [96.5, 97.9, 97.8, 97.1, 93.4, 84.1, 67.2, 60.6, 76.0, 88.3, 90.4, 94.0],
    [94.7, 97.5, 97.4, 95.4, 96.0, 95.5, 93.1, 91.4, 96.2, 94.4, 92.1, 91.6],
])

# ── TPMFD forcing: switch to extended file (covers 2000-2019) ──
# Original config uses 2000-2005 only → need 2000-2019 for extended calibration
TPMFD_TEMP_FILE = r"D:\sphy\sphy3.0\SPHY-3.0\inputs\force\tmean_daily_TPMFD_2000_2019_hunza.nc"

# ── Calibration: 2009 spinup → 2010-2012 eval (3 years) ──
# 2010 has largest flood peak (1928 m³/s) → best for flood calibration.
# 2001-2004 reserved for independent validation (5yr gap test).
# NOTE: 2005-2007 obs data is all zeros — gap, cannot use.
SPINUP_YEARS = 1
CALIB_YEARS  = [2010, 2011, 2012]

# ── SCA config ──
SCA_THRESHOLD    = 10.0
SCA_CALIB_BANDS  = [2, 3]          # B2(3500-4500m) + B3(4500-5500m)
SCA_BAND_WEIGHTS = {2: 2.0, 3: 1.0}  # B2 2×: cleaner seasonal snow signal

# ── Composite objective weights ──
PEAK_WEIGHT = 0.3       # w_peak: |β_AMS - 1| penalty
SCA_WEIGHT  = 0.05      # w_sca:  SCA_RMSE/100 regularizer

# ══════════════════════════════════════════════════════════════
# Parameter Definitions — 17 free (2 soft-locked from Phase 1)
# ══════════════════════════════════════════════════════════════
# Ranges widened vs Phase 1 for TPMFD (no Tcorr → colder input T →
# DDF values need headroom to compensate). Historical bounds that
# were hit: DDFG→6.0, DDFDG→3.0, DDFS→7.93, SRFG→2.20, TT→1.83.
# Sources: Lutz 2016 (PLOS ONE), FutureWater SPHY manual 3.1,
#          Latif 2020 (Hunza alphaGw), Wijngaard 2017.

PARAM_DEFS = {
    # ── Snow (5) ──
    "TCrit":      ("SNOW",         -1.5,   1.5,   -0.5),
    "DDFS":       ("SNOW",          2.0,   8.0,    5.0),   # standard range, not widened
    "SnowSC":     ("SNOW",          0.10,  0.50,   0.25),
    "SnowF":      ("SNOW",          0.10,  0.50,   0.16),
    "Trefreeze":  ("SNOW",         -5.0,   0.0,   -2.0),   # refreeze threshold (Debele 2010), default -2°C

    # ── Glacier (8) ──
    "DDFG":       ("GLACIER",       1.0,   8.0,    4.0),   # narrowed: was [1,12]
    "DDFDG":      ("GLACIER",       0.3,   6.0,    1.5),   # narrowed: was [0.3,8]
    "SRFG":       ("GLACIER",       0.3,   3.0,    1.0),   # widened lower, tightened upper
    "SRFDG":      ("GLACIER",       0.1,   2.0,    0.6),   # widened lower, tightened upper
    "TT":         ("GLACIER",      -2.0,   3.0,    0.0),
    "k_cold":     ("GLACIER",       0.005, 0.50,   0.15),
    "f_refreeze": ("GLACIER",       0.10,  0.50,   0.45),
    "GlacF":      ("GLACIER",       0.25,  0.70,   0.50),

    # ── Groundwater (2) ──
    #   alphaGw: baseflow recession. Latif 2020 Hunza: 0.003-0.005.
    #            S7 got 0.0039, Phase2 got 0.0067. Wider range for
    #            consolidated model with different physics.
    #   deltaGw: groundwater delay (days). Phase2 got 5.1, S7 got 13.1.
    "alphaGw":    ("GROUNDW_PARS",  0.0005, 0.050,  0.004),
    "deltaGw":    ("GROUNDW_PARS",  1.0,   30.0,   10.0),

    # ── Infiltration (1) ──
    "K_eff":      ("INFILTRATION",  0.5,   2.0,    1.72),

    # ── Routing (1) ──
    #   kx: channel routing recession. Phase2 got 0.345 (SCA-constrained),
    #       S7 got 0.96 (KGE-only, parameter compensation artifact).
    #       Range [0.30, 0.98] covers both.
    "kx":         ("ROUTING",       0.30,  0.98,   0.60),
}

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 't'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'e'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'r'), exist_ok=True)

# ══════════════════════════════════════════════════════════════
# Utility Functions
# ══════════════════════════════════════════════════════════════

def read_tss_file(filepath):
    """Read SPHY TSS file, return (timesteps, discharge_array)."""
    try:
        with open(filepath, 'r') as f:
            f.readline()
            num_loc = int(f.readline().strip())
            f.readline()
            f.readline()
            for _ in range(num_loc):
                pos = f.tell()
                line = f.readline().strip()
                if not line or line.replace('.','').replace('e','').replace('+','').replace('-','').split()[0].isdigit():
                    f.seek(pos)
                    break
            data = np.loadtxt(f)
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        return data[:, 0].astype(int), data[:, 1:]
    except Exception:
        return None, None


def calc_kge(sim, obs):
    """KGE and components (r, alpha, beta)."""
    mask = ~(np.isnan(sim) | np.isnan(obs))
    s, o = sim[mask], obs[mask]
    if len(s) < 5:
        return np.nan, np.nan, np.nan, np.nan
    mu_s, mu_o = np.mean(s), np.mean(o)
    std_s = np.std(s, ddof=1) if len(s) > 1 else 0
    std_o = np.std(o, ddof=1) if len(o) > 1 else 0
    r = np.corrcoef(s, o)[0, 1] if std_s > 0 and std_o > 0 else 0
    alpha = std_s / std_o if std_o > 0 else 1
    beta = mu_s / mu_o if mu_o > 0 else 1
    kge = 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)
    return kge, r, alpha, beta


def calc_ams_bias(sim_monthly, obs_monthly):
    """Annual Maximum Series bias: β_AMS = mean(Q_sim_AMS) / mean(Q_obs_AMS).

    Uses monthly max as AMS proxy (observed data is monthly).
    Monthly max slightly underestimates true daily max but is
    consistent across years → unbiased comparison.
    """
    sim_ams = sim_monthly.resample('YE').max()
    obs_ams = obs_monthly.resample('YE').max()
    common = sim_ams.index.intersection(obs_ams.index)
    if len(common) < 2:
        return np.nan
    s = sim_ams.loc[common].values.flatten()
    o = obs_ams.loc[common].values.flatten()
    mask = ~(np.isnan(s) | np.isnan(o))
    if sum(mask) < 2:
        return np.nan
    return float(np.mean(s[mask]) / np.mean(o[mask]))


def load_observed():
    """Load observed monthly discharge from Excel."""
    obs = pd.read_excel(OBS_FILE, sheet_name='Streamflows')
    obs = obs[obs['Year / Month'].notna()].copy()
    obs['Date'] = pd.to_datetime(obs['Year / Month'])
    obs = obs.set_index('Date')
    obs['Discharge'] = pd.to_numeric(obs['Dainyor Br.'], errors='coerce')
    return obs[['Discharge']].dropna()


# Pre-load observed data (shared across threads)
OBSERVED = load_observed()


# ══════════════════════════════════════════════════════════════
# SCA Computation — Full 12-month RMSE
# ══════════════════════════════════════════════════════════════

def compute_full_year_sca_rmse(csv_path, start_year, end_year, calib_bands, modis_clim):
    """Compute full 12-month SCA RMSE across calibration bands.

    Returns dict with: rmse, bias, band_errors, monthly_clim, monthly_err.
    """
    df = pd.read_csv(csv_path)
    if start_year:
        df = df[df['year'] >= start_year]
    if end_year:
        df = df[df['year'] <= end_year]

    band_cols = [c for c in df.columns if c not in ['year', 'month', 'day', 'doy']]
    n_bands = min(len(band_cols), 5)

    monthly_sum = np.zeros((n_bands, 12))
    monthly_count = np.zeros((n_bands, 12))
    for _, row in df.iterrows():
        m = int(row['month']) - 1
        for bi in range(n_bands):
            v = row[band_cols[bi]]
            if not pd.isna(v):
                monthly_sum[bi, m] += float(v)
                monthly_count[bi, m] += 1

    monthly_clim = np.full((n_bands, 12), np.nan)
    mask = monthly_count > 0
    monthly_clim[mask] = monthly_sum[mask] / monthly_count[mask]

    band_errors = {}
    band_rmse_weighted = []
    for bi in calib_bands:
        if bi >= n_bands:
            continue
        band_errs = []
        for m in range(12):
            if not np.isnan(monthly_clim[bi, m]):
                band_errs.append(monthly_clim[bi, m] - modis_clim[bi, m])
        if band_errs:
            errs_arr = np.array(band_errs)
            b_rmse = float(np.sqrt(np.mean(errs_arr ** 2)))
            b_bias = float(np.mean(errs_arr))
            band_errors[bi] = {'rmse': b_rmse, 'bias': b_bias}
            w = SCA_BAND_WEIGHTS.get(bi, 1.0)
            band_rmse_weighted.append((b_rmse, w))

    if not band_rmse_weighted:
        return {'rmse': np.nan, 'bias': np.nan,
                'band_errors': {}, 'monthly_clim': monthly_clim,
                'monthly_err': None}

    total_w = sum(w for _, w in band_rmse_weighted)
    rmse = float(sum(b_rmse * w for b_rmse, w in band_rmse_weighted) / total_w)
    bias = float(np.mean([be['bias'] for be in band_errors.values()]))

    monthly_err = np.full((n_bands, 12), np.nan)
    for bi in range(n_bands):
        for m in range(12):
            if not np.isnan(monthly_clim[bi, m]):
                monthly_err[bi, m] = monthly_clim[bi, m] - modis_clim[bi, m]

    return {'rmse': rmse, 'bias': bias, 'band_errors': band_errors,
            'monthly_clim': monthly_clim, 'monthly_err': monthly_err}


# ══════════════════════════════════════════════════════════════
# Composite Objective
# ══════════════════════════════════════════════════════════════

def composite_objective(kge, beta_ams, sca_rmse):
    """Composite objective (minimize).

    obj = -KGE + w_peak × |β_AMS - 1| + w_sca × SCA_RMSE/100

    Terms:
      -KGE:      primary driver, range ~[-0.9, 0.0]
      PeakBias:  penalizes systematic AMS error, range ~[0, 0.3]
      SCA:       soft regularizer, range ~[0.01, 0.04]

    NaN-safe: skips terms whose inputs are NaN.
    """
    obj = -kge if not np.isnan(kge) else 10.0
    if not np.isnan(beta_ams):
        obj += PEAK_WEIGHT * abs(beta_ams - 1.0)
    if not np.isnan(sca_rmse):
        obj += SCA_WEIGHT * sca_rmse / 100.0
    return obj


# ══════════════════════════════════════════════════════════════
# Config & Model Runner
# ══════════════════════════════════════════════════════════════

def make_config(param_values, eval_dir):
    """Create config with TPMFD base, SCA enabled, all 17 params free."""
    config = configparser.RawConfigParser()
    config.read(BASE_CONFIG, encoding='utf-8-sig')

    # Timing — SPHY 3.1.1 needs BOTH old-style and _timestep1 keys
    start_year = CALIB_YEARS[0] - SPINUP_YEARS
    end_year   = CALIB_YEARS[-1]
    for key, val in [
        ('startyear', start_year), ('startmonth', 1), ('startday', 1),
        ('endyear', end_year), ('endmonth', 12), ('endday', 31),
        ('startyear_timestep1', start_year), ('startmonth_timestep1', 1),
        ('startday_timestep1', 1),
    ]:
        config.set('TIMING', key, str(val))
    config.set('TIMING', 'spinupyears', str(SPINUP_YEARS))

    # Output dir — forward slashes (PCRaster/GDAL on Windows)
    p = eval_dir.replace('\\', '/')
    if not p.endswith('/'):
        p += '/'
    if not config.has_section('DIRS'):
        config.add_section('DIRS')
    config.set('DIRS', 'outputdir', p)

    # Reporting: minimal
    if not config.has_section('REPORTING'):
        config.add_section('REPORTING')
    config.set('REPORTING', 'reptab', 'reporting_qall.csv')

    # CLIMATE: Tcorr = 0 (TPMFD raw Tmean, no correction needed)
    # Switch to extended TPMFD file (2000-2019) for longer calibration
    if not config.has_section('CLIMATE'):
        config.add_section('CLIMATE')
    config.set('CLIMATE', 'Tcorr_monthly', '0,0,0,0,0,0,0,0,0,0,0,0')
    config.set('CLIMATE', 'Tcorr_scale', '0.0')
    config.set('CLIMATE', 'Tcorr_fact', '0.0')
    config.set('CLIMATE', 'tempnetcdf', TPMFD_TEMP_FILE)

    # SCA: enabled for regularizer + diagnostics
    if not config.has_section('SCA'):
        config.add_section('SCA')
    config.set('SCA', 'sca_flag', '1')
    config.set('SCA', 'sca_threshold', str(SCA_THRESHOLD))
    config.set('SCA', 'sca_weight', '0.3')
    config.set('SCA', 'sca_bands', ','.join(str(b) for b in SCA_CALIB_BANDS))

    # Set all 17 parameters
    for pname, val in param_values.items():
        if pname in PARAM_DEFS:
            section = PARAM_DEFS[pname][0]
        else:
            continue
        if not config.has_section(section):
            config.add_section(section)
        config.set(section, pname.lower(), str(val))

    # Write config
    fd, cfg_path = tempfile.mkstemp(dir=os.path.join(OUTPUT_DIR, 't'),
                                     prefix='dv1_', suffix='.cfg')
    os.close(fd)
    with open(cfg_path, 'w', encoding='utf-8') as f:
        config.write(f)
    return cfg_path


def run_sphy(cfg_path, eval_dir, capture_errors=False):
    """Run SPHY consolidated model via wrapper, return (success, stderr).

    The consolidated wrapper (run_sphy_consolidated.py) handles
    sys.path and cwd internally — no cwd=eval_dir needed here.
    Uses DEVNULL for stdout to avoid memory buildup from reader
    threads when running parallel SPHY processes.
    """
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    stderr_target = subprocess.PIPE if capture_errors else subprocess.DEVNULL
    try:
        cmd = [sys.executable, '-u', MODEL_SCRIPT, cfg_path, eval_dir]
        result = subprocess.run(cmd, check=False,
                                stdout=subprocess.DEVNULL,
                                stderr=stderr_target,
                                timeout=1200, creationflags=creationflags)
        ok = result.returncode == 0
        err_text = result.stderr.decode('utf-8', errors='replace') if capture_errors and result.stderr else ""
        return (ok, err_text) if capture_errors else ok
    except subprocess.TimeoutExpired:
        return (False, "TimeoutExpired") if capture_errors else False
    except Exception as e:
        return (False, str(e)) if capture_errors else False


def extract_discharge(eval_dir, years):
    """Extract monthly-mean discharge from QAllDTS.tss for KGE."""
    ts, vals = read_tss_file(os.path.join(eval_dir, 'QAllDTS.tss'))
    if ts is None or vals is None:
        return pd.DataFrame()
    discharge = vals[:, 0] if vals.shape[1] >= 1 else vals.flatten()
    start_date = pd.Timestamp(f'{years[0] - SPINUP_YEARS}-01-01')
    df = pd.DataFrame({'Discharge': discharge})
    df.index = pd.date_range(start=start_date, periods=len(df), freq='D')
    df = df[df.index.year.isin(years)]
    df_monthly = df.resample('ME').mean()
    return df_monthly


# ══════════════════════════════════════════════════════════════
# Single Evaluation (for DE)
# ══════════════════════════════════════════════════════════════

_eval_counter = [0]

def single_eval(x):
    """Evaluate one parameter set. Returns composite objective (minimize)."""
    param_names = list(PARAM_DEFS.keys())
    param_dict = {name: x[i] for i, name in enumerate(param_names)}

    eval_dir = os.path.join(OUTPUT_DIR, 'e', uuid.uuid4().hex[:6])
    os.makedirs(eval_dir, exist_ok=True)

    t0 = time.time()
    try:
        cfg_path = make_config(param_dict, eval_dir)
        ok = run_sphy(cfg_path, eval_dir)

        try: os.remove(cfg_path)
        except: pass

        if not ok:
            try: shutil.rmtree(eval_dir)
            except: pass
            return 1e10

        # ── 1. KGE (primary driver) ──
        sim_df = extract_discharge(eval_dir, CALIB_YEARS)
        kge = np.nan
        r_val, alpha_val, beta_val = np.nan, np.nan, np.nan
        qsim, qobs = np.nan, np.nan

        if not sim_df.empty and len(sim_df) >= 12:
            common = sim_df.index.intersection(OBSERVED.index)
            if len(common) >= 12:
                s = sim_df.loc[common, 'Discharge'].values
                o = OBSERVED.loc[common, 'Discharge'].values
                kge, r_val, alpha_val, beta_val = calc_kge(s, o)
                qsim, qobs = np.mean(s), np.mean(o)

        if np.isnan(kge):
            try: shutil.rmtree(eval_dir)
            except: pass
            return 1e10

        # ── 2. SCA RMSE (regularizer + diagnostics) ──
        sca_csv = os.path.join(eval_dir, 'sca_daily.csv')
        sca_rmse = np.nan
        sca_bias = np.nan
        band_errors = {}
        if os.path.exists(sca_csv):
            sca_result = compute_full_year_sca_rmse(
                sca_csv, CALIB_YEARS[0], CALIB_YEARS[-1],
                SCA_CALIB_BANDS, MODIS_SCA_CLIM)
            sca_rmse = sca_result['rmse']
            sca_bias = sca_result['bias']
            band_errors = sca_result.get('band_errors', {})

        # ── 3. AMS bias (peak flow) ──
        # Uses monthly max as AMS proxy (obs is monthly, sim is resampled)
        if not sim_df.empty and len(sim_df) >= 12:
            common = sim_df.index.intersection(OBSERVED.index)
            beta_ams = calc_ams_bias(
                sim_df.loc[common, 'Discharge'],
                OBSERVED.loc[common, 'Discharge'])
        else:
            beta_ams = np.nan

        # ── 4. Composite objective ──
        obj = composite_objective(kge, beta_ams, sca_rmse)

        elapsed = time.time() - t0

        # ── Log ──
        _eval_counter[0] += 1
        cnt = _eval_counter[0]

        flag = "**" if kge > 0.70 else ("++" if kge > 0.50 else ("+" if kge > 0.30 else "."))
        sca_str = f"SCA={sca_rmse:.1f}%" if not np.isnan(sca_rmse) else "SCA=N/A"
        ams_str = f"βAMS={beta_ams:.3f}" if not np.isnan(beta_ams) else "βAMS=N/A"
        print(f"  [{cnt:4d} {flag}] KGE={kge:.4f} r={r_val:.3f} α={alpha_val:.3f} β={beta_val:.3f} "
              f"{sca_str} {ams_str} Obj={obj:.4f} ({elapsed:.0f}s)", flush=True)

        # Save results with KGE > 0.50
        if kge > 0.50:
            log_file = os.path.join(OUTPUT_DIR, 'r', 'pa_v1.jsonl')
            record = {
                'timestamp': datetime.now().isoformat(),
                'KGE': round(float(kge), 4),
                'r': round(float(r_val), 4) if not np.isnan(r_val) else None,
                'alpha': round(float(alpha_val), 4) if not np.isnan(alpha_val) else None,
                'beta': round(float(beta_val), 4) if not np.isnan(beta_val) else None,
                'Qs': round(float(qsim), 1) if not np.isnan(qsim) else None,
                'Qo': round(float(qobs), 1) if not np.isnan(qobs) else None,
                'sca_rmse': round(float(sca_rmse), 2) if not np.isnan(sca_rmse) else None,
                'sca_bias': round(float(sca_bias), 2) if not np.isnan(sca_bias) else None,
                'beta_ams': round(float(beta_ams), 4) if not np.isnan(beta_ams) else None,
                'composite_obj': round(float(obj), 4),
                'band_rmse': band_errors,
                'params': {k: round(float(v), 4) for k, v in param_dict.items()},
            }
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')

        # Cleanup
        try: shutil.rmtree(eval_dir)
        except: pass

        return float(obj)

    except Exception as e:
        print(f"  [EE] {e}", flush=True)
        try: shutil.rmtree(eval_dir)
        except: pass
        return 1e10


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════

def main(popsize=25, maxiter=40, workers=12, seed=42):
    run_start = datetime.now()

    # ── Load Phase 1 results (winter baseflow) ──
    phase1_file = os.path.join(OUTPUT_DIR, 'r', 'phase1_best.json')
    phase1_lock = None
    if os.path.exists(phase1_file):
        with open(phase1_file, 'r', encoding='utf-8') as f:
            phase1_lock = json.load(f)
        p1 = phase1_lock['phase2_soft_lock']
        print("=" * 70)
        print("  SPHY Two-Stage DE Calibration — Phase 2 (Full Tuning)")
        print(f"  Phase 1 results loaded: {phase1_file}")
        n_p1_params = len(phase1_lock['best_params'])
        print(f"  Phase 1 params ({n_p1_params}): {', '.join(phase1_lock['best_params'].keys())}")
        for pname, pval in phase1_lock['best_params'].items():
            print(f"    {pname}: {pval}")
        print(f"  Winter |β_DJF-1|: {phase1_lock['best_obj']:.6f}")
        print(f"  Soft lock (±30%):")
        for pname, (lo, hi) in p1.items():
            print(f"    {pname}: [{lo:.6f}, {hi:.6f}]")
    else:
        print("=" * 70)
        print("  SPHY Single-Stage DE Calibration — Consolidated Model v1")
        print(f"  ⚠ No Phase 1 lock file found — running with full ranges")

    print(f"  Model:  D:\\claude\\projects\\sphy\\model\\sphy.py (3.1.1 consolidated)")
    print(f"  Wrapper: {os.path.basename(MODEL_SCRIPT)}")
    print(f"  Base config: {os.path.basename(BASE_CONFIG)} (TPMFD, Tcorr=0)")
    print(f"  Years: {CALIB_YEARS} ({len(CALIB_YEARS)}yr eval, {SPINUP_YEARS}yr spinup)")
    print(f"  Params: {len(PARAM_DEFS)} free")
    print(f"  Objective: -KGE + {PEAK_WEIGHT}×|βAMS-1| + {SCA_WEIGHT}×SCA_RMSE/100")
    print(f"  DE: strategy=rand1bin, popsize={popsize}, maxiter={maxiter}, workers={workers}")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"  Bounds:")
    for name, (sec, lo, hi, dflt) in PARAM_DEFS.items():
        # Mark widened ranges
        old_ranges = {
            'DDFS': (2,8), 'DDFG': (1,6), 'DDFDG': (0.3,3),
            'SRFG': (0.5,2.5), 'SRFDG': (0.2,1.5), 'TT': (-2,2),
            'k_cold': (0.05,0.5), 'GlacF': (0.30,0.65),
            'Trefreeze': (-5.0, 0.0),  # newly added (was fixed at -2.0)
        }
        marker = ""
        if name in old_ranges:
            old_lo, old_hi = old_ranges[name]
            if lo < old_lo or hi > old_hi:
                marker = f"  ← widened from [{old_lo},{old_hi}]"
        # Mark soft-locked params
        if phase1_lock and name in p1:
            lock_lo, lock_hi = p1[name]
            marker = f"  ← Phase1 soft-lock [{lock_lo:.4f}, {lock_hi:.4f}]"
        print(f"    {name:>12s} [{lo:>7.3f}, {hi:>7.3f}]  default={dflt}{marker}")
    print(f"  SCA: threshold={SCA_THRESHOLD}mm, bands={SCA_CALIB_BANDS}")
    print("=" * 70)

    # Parameter bounds — apply Phase 1 soft lock if available
    param_names = list(PARAM_DEFS.keys())
    bounds = []
    for p in param_names:
        lo, hi = PARAM_DEFS[p][1], PARAM_DEFS[p][2]
        if phase1_lock and p in p1:
            lock_lo, lock_hi = p1[p]
            # Clamp soft lock within original bounds
            lo = max(lo, lock_lo)
            hi = min(hi, lock_hi)
        bounds.append((lo, hi))

    # Run DE
    print(f"\n{'─'*70}")
    phase_label = "Phase 2" if phase1_lock else "single-stage"
    print(f"  Starting {phase_label} DE (KGE+PeakBias+SCA composite)...")
    print(f"  PopSize={popsize}, MaxIter={maxiter}, Workers={workers}")
    print(f"  Max evals ≈ {popsize * (maxiter + 1)}")
    print(f"{'─'*70}\n")

    t_start = time.time()

    result = differential_evolution(
        single_eval,
        bounds,
        strategy='rand1bin',       # better exploration for 17-D multimodal space
        maxiter=maxiter,
        popsize=popsize,
        tol=0.001,
        mutation=(0.5, 1.5),       # wider dithering for global search
        recombination=0.7,
        seed=seed,
        workers=workers,
        updating='deferred',
    )

    elapsed = time.time() - t_start
    print(f"\n{'─'*70}")
    print(f"  DE Complete!  Elapsed: {elapsed/60:.1f} min ({elapsed/3600:.2f}h)")
    print(f"  Best objective: {result.fun:.6f}")
    print(f"  Message: {result.message}")
    print(f"  NFE: {result.nfev}")
    print(f"{'─'*70}")

    # ── Best parameters ──
    best_params = {name: result.x[i] for i, name in enumerate(param_names)}
    print(f"\n  Best Parameters (17 total):")
    for name, val in best_params.items():
        lo, hi = PARAM_DEFS[name][1], PARAM_DEFS[name][2]
        dflt = PARAM_DEFS[name][3]
        at_lo = abs(val - lo) < 0.001 * (hi - lo)
        at_hi = abs(val - hi) < 0.001 * (hi - lo)
        marker = "← HIT BOUND" if at_lo else ("→ HIT BOUND" if at_hi else "")
        print(f"    {name:>12s}: {val:8.4f}  [{lo:.3f}, {hi:.3f}]  default={dflt}  {marker}")

    # ── Re-evaluate best with full diagnostics ──
    print(f"\n{'─'*70}")
    print(f"  Re-evaluating best parameters with diagnostic outputs...")
    print(f"{'─'*70}")

    best_dir = os.path.join(OUTPUT_DIR, 'r', 'best')
    os.makedirs(best_dir, exist_ok=True)

    MAX_RETRIES = 3
    ok = False
    last_err = ""
    for attempt in range(1, MAX_RETRIES + 1):
        if os.path.exists(best_dir):
            for f in os.listdir(best_dir):
                fp = os.path.join(best_dir, f)
                try:
                    if os.path.isfile(fp): os.unlink(fp)
                    elif os.path.isdir(fp): shutil.rmtree(fp)
                except: pass
        cfg_path = make_config(best_params, best_dir)
        ok, err_text = run_sphy(cfg_path, best_dir, capture_errors=True)
        try: os.remove(cfg_path)
        except: pass
        last_err = err_text
        if ok:
            break
        print(f"  Re-run attempt {attempt}/{MAX_RETRIES} failed, "
              f"{'retrying...' if attempt < MAX_RETRIES else 'giving up.'}",
              flush=True)
        if err_text:
            short = err_text.strip()[-300:]
            print(f"  Stderr: ...{short}", flush=True)
        if attempt < MAX_RETRIES:
            import time as _time
            _time.sleep(5)

    if ok:
        # Full diagnostics
        sim_df = extract_discharge(best_dir, CALIB_YEARS)
        kge, r_val, alpha_val, beta_val = np.nan, np.nan, np.nan, np.nan
        qsim, qobs = np.nan, np.nan
        beta_ams = np.nan
        if not sim_df.empty:
            common = sim_df.index.intersection(OBSERVED.index)
            if len(common) >= 12:
                s = sim_df.loc[common, 'Discharge'].values
                o = OBSERVED.loc[common, 'Discharge'].values
                kge, r_val, alpha_val, beta_val = calc_kge(s, o)
                qsim, qobs = np.mean(s), np.mean(o)
                beta_ams = calc_ams_bias(
                    sim_df.loc[common, 'Discharge'],
                    OBSERVED.loc[common, 'Discharge'])

        sca_rmse = np.nan
        sca_bias = np.nan
        band_errors = {}
        sca_csv = os.path.join(best_dir, 'sca_daily.csv')
        if os.path.exists(sca_csv):
            sca_result = compute_full_year_sca_rmse(
                sca_csv, CALIB_YEARS[0], CALIB_YEARS[-1],
                SCA_CALIB_BANDS, MODIS_SCA_CLIM)
            sca_rmse = sca_result['rmse']
            sca_bias = sca_result['bias']
            band_errors = sca_result.get('band_errors', {})

        obj = composite_objective(kge, beta_ams, sca_rmse)

        print(f"\n  Best Model Diagnostics:")
        print(f"    KGE       = {kge:.4f}" if not np.isnan(kge) else "    KGE       = N/A")
        if not np.isnan(r_val):
            print(f"    r         = {r_val:.4f}")
            print(f"    alpha     = {alpha_val:.4f}")
            print(f"    beta      = {beta_val:.4f}")
            print(f"    Qsim      = {qsim:.1f} m³/s")
            print(f"    Qobs      = {qobs:.1f} m³/s")
        ams_str = f"βAMS={beta_ams:.4f}" if not np.isnan(beta_ams) else "βAMS=N/A"
        print(f"    AMS bias  = {ams_str}")
        sca_str = f"SCA_RMSE={sca_rmse:.1f}% bias={sca_bias:+.1f}%" if not np.isnan(sca_rmse) else "SCA=N/A"
        print(f"    SCA       = {sca_str}")
        for bi, be in band_errors.items():
            print(f"    Band {bi} RMSE = {be['rmse']:.2f}%, bias = {be['bias']:+.2f}%")
        print(f"    CompositeObj = {obj:.4f}")

        # Monthly SCA error table
        if sca_result.get('monthly_err') is not None:
            print(f"\n  Monthly SCA Error (SPHY - MODIS, %):")
            band_names = ['B0:valley', 'B1:lowMont', 'B2:snowTr', 'B3:glacier', 'B4:highAcc']
            header = f"  {'Band':<14} " + " ".join([f"{m:>7}" for m in
                ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']])
            print(header)
            print("  " + "-" * (len(header) - 2))
            for bi in range(min(5, sca_result['monthly_err'].shape[0])):
                line = f"  {band_names[bi]:<14} "
                for m in range(12):
                    err = sca_result['monthly_err'][bi, m]
                    if not np.isnan(err):
                        line += f"{err:+7.1f} "
                    else:
                        line += "    N/A "
                print(line)

        # Save final result
        final_file = os.path.join(OUTPUT_DIR, 'r', 'best_v1.json')
        final_result = {
            'version': 'consolidated_v1',
            'KGE': round(float(kge), 4) if not np.isnan(kge) else None,
            'r': round(float(r_val), 4) if not np.isnan(r_val) else None,
            'alpha': round(float(alpha_val), 4) if not np.isnan(alpha_val) else None,
            'beta': round(float(beta_val), 4) if not np.isnan(beta_val) else None,
            'Qs': round(float(qsim), 1) if not np.isnan(qsim) else None,
            'Qo': round(float(qobs), 1) if not np.isnan(qobs) else None,
            'beta_ams': round(float(beta_ams), 4) if not np.isnan(beta_ams) else None,
            'sca_rmse': round(float(sca_rmse), 2) if not np.isnan(sca_rmse) else None,
            'sca_bias': round(float(sca_bias), 2) if not np.isnan(sca_bias) else None,
            'composite_obj': round(float(obj), 4),
            'band_errors': band_errors,
            'params': {k: round(float(v), 4) for k, v in best_params.items()},
            'config': {
                'n_params': len(PARAM_DEFS),
                'calib_years': CALIB_YEARS,
                'sca_threshold': SCA_THRESHOLD,
                'sca_calib_bands': SCA_CALIB_BANDS,
                'peak_weight': PEAK_WEIGHT,
                'sca_weight': SCA_WEIGHT,
                'params': {name: list(defn[:3]) for name, defn in PARAM_DEFS.items()},
            },
            'de_result': {
                'success': result.success,
                'nfev': result.nfev,
                'message': result.message,
                'elapsed_min': round(elapsed/60, 1),
            },
        }
        with open(final_file, 'w', encoding='utf-8') as f:
            json.dump(final_result, f, indent=2, ensure_ascii=False)
        print(f"\n  Result saved: {final_file}")
    else:
        print("  Best model re-run FAILED!")
        if last_err:
            print(f"  Last error: {last_err.strip()[-500:]}", flush=True)

    # ── Summary of good runs ──
    log_file = os.path.join(OUTPUT_DIR, 'r', 'pa_v1.jsonl')
    if os.path.exists(log_file):
        records = []
        with open(log_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    rec = json.loads(line.strip())
                    ts = datetime.fromisoformat(rec['timestamp'])
                    if ts >= run_start:
                        records.append(rec)
                except: pass
        if records:
            print(f"\n  Logged {len(records)} runs with KGE>0.30 (this session)")
            best_kge = max(records, key=lambda r: r.get('KGE', -999))
            best_obj = min(records, key=lambda r: r.get('composite_obj', 999))
            print(f"  Best KGE:      {best_kge['KGE']:.4f} "
                  f"(SCA_RMSE={best_kge.get('sca_rmse','N/A')}, "
                  f"βAMS={best_kge.get('beta_ams','N/A')})")
            print(f"  Best Obj:      {best_obj['composite_obj']:.4f} "
                  f"(KGE={best_obj.get('KGE','N/A')})")
        else:
            print(f"\n  ⚠ No KGE>0.30 runs this session")

    print(f"\n{'='*70}")
    print(f"  Single-Stage DE Complete!")
    print(f"  Total time: {elapsed/60:.1f} min")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"{'='*70}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description='SPHY Single-Stage DE Calibration — Consolidated Model v1')
    parser.add_argument('--popsize', type=int, default=25,
                        help='DE population size (default: 25)')
    parser.add_argument('--maxiter', type=int, default=40,
                        help='DE max iterations (default: 40)')
    parser.add_argument('--workers', type=int, default=12,
                        help='Parallel workers (default: 12)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    args = parser.parse_args()
    main(popsize=args.popsize, maxiter=args.maxiter,
         workers=args.workers, seed=args.seed)
