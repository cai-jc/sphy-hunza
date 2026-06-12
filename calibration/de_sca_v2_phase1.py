#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SPHY Phase 1: SCA-Only DE Calibration (Lutz 2016 Step 1)
=========================================================
Pure SCA calibration to lock snow + glacier parameters.
Only snow/glacier params are calibrated against full-year
(12-month) MODIS SCA climatology. Baseflow/routing params
are fixed at V7 defaults.

Key improvements over de_sca_v1:
  1. Full 12-month SCA RMSE (not just MJJ 3 months)
  2. 4-year calibration period (2001-2004, vs 2 years)
  3. SCA-only objective (not KGE+SCA dual — avoids KGE
     dominating the optimization)
  4. Only snow+glacier params (12 free, not 17)

References:
  - Lutz et al. (2016) PLoS ONE — step-wise calibration
  - Finger et al. (2015) WRR — multi-dataset constraint
  - Riboust et al. (2019) — full-year SCA per elevation band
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
OUTPUT_DIR   = r"D:\o\de_sca_v3_phase1"

# ── MODIS SCA climatology (2000-2009, 5 elevation bands, 12 months) ──
MODIS_SCA_CLIM = np.array([
    [17.1, 14.2,  8.9,  4.8,  1.1,  0.3,  0.0,  0.0,  0.2,  0.7,  2.3,  8.8],  # B0: 1500-2500m
    [55.4, 55.2, 43.1, 32.4, 13.5,  5.0,  1.1,  0.7,  3.0,  6.6, 15.3, 38.9],  # B1: 2500-3500m
    [83.8, 86.8, 85.0, 81.0, 61.0, 40.2, 16.7, 10.0, 26.5, 46.6, 58.4, 75.9],  # B2: 3500-4500m
    [96.5, 97.9, 97.8, 97.1, 93.4, 84.1, 67.2, 60.6, 76.0, 88.3, 90.4, 94.0],  # B3: 4500-5500m
    [94.7, 97.5, 97.4, 95.4, 96.0, 95.5, 93.1, 91.4, 96.2, 94.4, 92.1, 91.6],  # B4: 5500-6500m
])

# ── Calibration: 4 years (2000 spinup → 2001-2004 eval) ──
SPINUP_YEARS = 1
CALIB_YEARS  = [2001, 2002, 2003, 2004]

# ── SCA parameters ──
SCA_THRESHOLD    = 10.0       # mm SWE for binary snow cover
SCA_CALIB_BANDS  = [2, 3]     # B2(3500-4500m) + B3(4500-5500m)
SCA_BAND_WEIGHTS = {2: 2.0, 3: 1.0}  # B2 2× weight: cleaner seasonal snow signal, 77pp range
                                       # B3 1× weight: MODIS value=3 bias ~1.8pp, 37pp range
SCA_KGE_FLOOR    = 0.20       # soft floor: penalize if KGE drops below this
SCA_KGE_PENALTY  = 5.0        # penalty multiplier for KGE below floor

# ══════════════════════════════════════════════════════════════
# Parameter Definitions — Phase 1: Snow + Glacier only (10 free)
# Fixed: alphaGw, deltaGw, K_eff, kx, k_cold, f_refreeze
# NOTE 2026-06-05: k_cold/f_refreeze removed (cold content disabled in glacier.py)
# ══════════════════════════════════════════════════════════════

PHASE1_PARAM_DEFS = {
    # ── Snow (4) ──
    #   DDFS: with radiation terms, DDFS should be lower (3-7 typical).
    #         FutureWater default 7.1, S7 calibrated 4.7, Hock 2005: 2-6.
    #   TCrit: literature consensus -1 to +1.5 for Hunza. Lutz 2016, Wijngaard 2017.
    #   SnowSC: 0.10-0.50. Wijngaard/Lutz use 0.5, S7 got lower (0.07).
    #          Lower bound raised from 0.01 to 0.10 to keep physical realism.
    #   SnowF: 0.10-0.50. Keep as before.
    "TCrit":      ("SNOW",         -1.5,   1.5,   -0.5),
    "DDFS":       ("SNOW",          2.0,   8.0,    5.0),
    "SnowSC":     ("SNOW",          0.10,  0.50,   0.25),
    "SnowF":      ("SNOW",          0.10,  0.50,   0.16),

    # ── Glacier (6) ──
    #   NOTE: k_cold and f_refreeze REMOVED 2026-06-05 — cold content
    #   mechanism disabled in glacier.py, now hard-coded to 0.
    #   Total free params: 4 snow + 6 glacier = 10 (was 12)
    #   DDFG: 1-6 mm/C/d WITH radiation terms.
    #         Clean ice DDF typically 4-8 without radiation, 1-6 with.
    #         Braithwaite 2008, FutureWater default 4.4, V22a=1.2, S7=13.5 (anomalous).
    #   DDFDG: 0.3-3.0. Debris-covered ice, typically 40-80% lower than DDFG.
    #          FutureWater default 0.7.
    #   SRFG: 0.5-2.5. Radiation factor for clean glacier ice.
    #         Hock 1999, FutureWater default 1.28.
    #   SRFDG: 0.2-1.5. Radiation factor for debris-covered ice.
    #          FutureWater default 0.86.
    #   TT: -2 to +2. Enhanced T-index snow/rain threshold.
    #       Physically, snow falls below 0°C, melts above. ±2°C around 0.
    #       Previous range [-8, 2] put TT=-5 as default (unphysical for snow).
    "DDFG":       ("GLACIER",       1.0,   6.0,    4.0),
    "DDFDG":      ("GLACIER",       0.3,   3.0,    1.5),
    "SRFG":       ("GLACIER",       0.5,   2.5,    1.30),
    "SRFDG":      ("GLACIER",       0.2,   1.5,    0.80),
    "TT":         ("GLACIER",      -2.0,   2.0,    0.0),
    "GlacF":      ("GLACIER",       0.30,  0.65,   0.50),
}

# Fixed parameters (from Phase 2 DE analysis of 90 high-KGE runs, 2026-06-05)
# alphaGw & deltaGw: HARD-LOCKED — pure groundwater params, zero flood impact
# K_eff & kx: SOFT DEFAULTS — will be freed in Phase 2 for flood-peak tuning
PHASE1_FIXED = {
    "alphaGw":   ("GROUNDW_PARS",   0.007),   # KGE peak from 90-run DE; literature 0.003-0.005
    "deltaGw":   ("GROUNDW_PARS",  12.0),     # high-KGE mid-range; balances smoothing vs summer response
    "K_eff":     ("INFILTRATION",   1.80),    # default, Phase 2 can tune (affects surface runoff→floods)
    "kx":        ("ROUTING",        0.35),    # default, Phase 2 MUST tune (core flood-peak param, r=-0.64)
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
    """KGE and components."""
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
# SCA Computation — Full 12-month RMSE (vs v1 MJJ-only)
# ══════════════════════════════════════════════════════════════

def compute_full_year_sca_rmse(csv_path, start_year, end_year, calib_bands, modis_clim):
    """Compute full 12-month SCA RMSE across all calibration bands.

    This is the KEY improvement over v1: all 12 months are constrained,
    not just MJJ (May-July). Winter/spring/autumn SCA now contributes
    to the objective, preventing the model from having wrong snow
    accumulation/melt timing outside the summer.

    Args:
        csv_path: Path to sca_daily.csv
        start_year, end_year: Filter records to this period
        calib_bands: List of band indices for RMSE
        modis_clim: (n_bands, 12) MODIS reference climatology

    Returns:
        dict with:
          - rmse: Full 12-month RMSE (%)
          - bias: Mean bias (SPHY - MODIS, %)
          - band_rmse: Per-band RMSE
          - monthly_clim: (n_bands, 12) SPHY monthly SCA
          - monthly_err: (n_bands, 12) SPHY - MODIS error
    """
    df = pd.read_csv(csv_path)
    if start_year:
        df = df[df['year'] >= start_year]
    if end_year:
        df = df[df['year'] <= end_year]

    band_cols = [c for c in df.columns if c not in ['year', 'month', 'day', 'doy']]
    n_bands = min(len(band_cols), 5)

    # ── Monthly climatology ──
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

    # ── Full 12-month RMSE — weighted per-band (B2 2×, B3 1×) ──
    # Per-band RMSE is computed first, then weighted-averaged.
    # This prevents B3 (more cells, MODIS value=3 bias) from
    # dominating B2 (cleaner seasonal snow signal, 77pp range).
    band_errors = {}
    band_rmse_weighted = []

    for bi in calib_bands:
        if bi >= n_bands:
            continue
        band_errs = []
        for m in range(12):  # ← ALL 12 MONTHS (key improvement over v1)
            if not np.isnan(monthly_clim[bi, m]):
                err = monthly_clim[bi, m] - modis_clim[bi, m]
                band_errs.append(err)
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

    # Weighted RMSE
    total_w = sum(w for _, w in band_rmse_weighted)
    rmse = float(sum(b_rmse * w for b_rmse, w in band_rmse_weighted) / total_w)
    # Overall bias (unweighted mean of per-band biases)
    bias = float(np.mean([be['bias'] for be in band_errors.values()]))

    # Monthly error matrix for diagnostics
    monthly_err = np.full((n_bands, 12), np.nan)
    for bi in range(n_bands):
        for m in range(12):
            if not np.isnan(monthly_clim[bi, m]):
                monthly_err[bi, m] = monthly_clim[bi, m] - modis_clim[bi, m]

    return {
        'rmse': rmse,
        'bias': bias,
        'band_errors': band_errors,
        'monthly_clim': monthly_clim,
        'monthly_err': monthly_err,
    }


# ══════════════════════════════════════════════════════════════
# Config & Model Runner
# ══════════════════════════════════════════════════════════════

def make_config(param_values, eval_dir):
    """Create config with TPMFD base, SCA enabled, Phase 1 params."""
    config = configparser.RawConfigParser()
    config.read(BASE_CONFIG, encoding='utf-8-sig')

    # Timing: 2000(spinup) + 2001-2004(eval)
    start_year = CALIB_YEARS[0] - SPINUP_YEARS
    end_year = CALIB_YEARS[-1]
    for key, val in [
        ('startyear', start_year), ('startmonth', 1), ('startday', 1),
        ('endyear', end_year), ('endmonth', 12), ('endday', 31),
        ('startyear_timestep1', start_year), ('startmonth_timestep1', 1),
        ('startday_timestep1', 1),
    ]:
        config.set('TIMING', key, str(val))
    config.set('TIMING', 'spinupyears', str(SPINUP_YEARS))

    # Output dir — use forward slashes (PCRaster/GDAL on Windows needs them)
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

    # CLIMATE: Tcorr = 0 (TPMFD raw Tmean)
    if not config.has_section('CLIMATE'):
        config.add_section('CLIMATE')
    config.set('CLIMATE', 'Tcorr_monthly', '0,0,0,0,0,0,0,0,0,0,0,0')
    config.set('CLIMATE', 'Tcorr_scale', '0.0')
    config.set('CLIMATE', 'Tcorr_fact', '0.0')

    # SCA: enabled
    if not config.has_section('SCA'):
        config.add_section('SCA')
    config.set('SCA', 'sca_flag', '1')
    config.set('SCA', 'sca_threshold', str(SCA_THRESHOLD))
    config.set('SCA', 'sca_weight', '0.3')
    config.set('SCA', 'sca_bands', ','.join(str(b) for b in SCA_CALIB_BANDS))

    # Set variable (Phase 1) parameters
    for pname, val in param_values.items():
        if pname in PHASE1_PARAM_DEFS:
            section = PHASE1_PARAM_DEFS[pname][0]
        elif pname in PHASE1_FIXED:
            section = PHASE1_FIXED[pname][0]
        else:
            continue
        if not config.has_section(section):
            config.add_section(section)
        config.set(section, pname.lower(), str(val))

    # Set fixed parameters
    for pname, (section, val) in PHASE1_FIXED.items():
        if not config.has_section(section):
            config.add_section(section)
        config.set(section, pname.lower(), str(val))

    # Write config
    fd, cfg_path = tempfile.mkstemp(dir=os.path.join(OUTPUT_DIR, 't'),
                                     prefix='p1_', suffix='.cfg')
    os.close(fd)
    with open(cfg_path, 'w', encoding='utf-8') as f:
        config.write(f)
    return cfg_path


def run_sphy(cfg_path, eval_dir, capture_errors=False):
    """Run SPHY model, return (success, stderr_text).

    Uses DEVNULL for stdout/stderr to avoid memory buildup from
    reader threads when running many parallel SPHY processes.
    This allows 12+ concurrent workers without MemoryError.

    Sets cwd=eval_dir so PCRaster TSS files are written to the
    eval directory, NOT the shared CWD. This prevents TSS file
    race conditions when running parallel SPHY subprocesses.

    Set capture_errors=True to capture stderr for debugging.
    """
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    stderr_target = subprocess.PIPE if capture_errors else subprocess.DEVNULL
    try:
        cmd = [sys.executable, '-u', MODEL_SCRIPT, cfg_path, eval_dir]
        result = subprocess.run(cmd, check=False,
                                stdout=subprocess.DEVNULL,
                                stderr=stderr_target,
                                timeout=1200, creationflags=creationflags,
                                cwd=eval_dir)
        ok = result.returncode == 0
        err_text = result.stderr.decode('utf-8', errors='replace') if capture_errors and result.stderr else ""
        return (ok, err_text) if capture_errors else ok
    except subprocess.TimeoutExpired:
        return (False, "TimeoutExpired") if capture_errors else False
    except Exception as e:
        return (False, str(e)) if capture_errors else False


def extract_discharge(eval_dir, years):
    """Extract monthly-mean discharge from QAllDTS.tss for given years.

    QAllDTS.tss contains daily values. This function aggregates to
    monthly means so KGE is computed at the correct temporal scale
    (monthly), matching the observed data (monthly streamflow).
    """
    ts, vals = read_tss_file(os.path.join(eval_dir, 'QAllDTS.tss'))
    if ts is None or vals is None:
        return pd.DataFrame()
    discharge = vals[:, 0] if vals.shape[1] >= 1 else vals.flatten()
    start_date = pd.Timestamp(f'{years[0] - SPINUP_YEARS}-01-01')
    df = pd.DataFrame({'Discharge': discharge})
    df.index = pd.date_range(start=start_date, periods=len(df), freq='D')
    df = df[df.index.year.isin(years)]
    # Aggregate daily → monthly mean (matches observed monthly data)
    df_monthly = df.resample('ME').mean()
    return df_monthly


# ══════════════════════════════════════════════════════════════
# Phase 1 Objective: SCA RMSE (with soft KGE floor)
# ══════════════════════════════════════════════════════════════

def phase1_objective(sca_rmse, kge=None):
    """Phase 1 objective: minimize SCA RMSE with soft KGE floor.

    Primary objective: minimize full 12-month SCA RMSE.
    Soft constraint: if KGE drops below SCA_KGE_FLOOR, add penalty.
    This prevents the optimization from finding SCA-perfect but
    hydrologically unrealistic parameters.

    Returns:
        obj: lower is better
    """
    obj = sca_rmse  # primary: minimize SCA error

    # Soft KGE floor penalty
    if kge is not None and not np.isnan(kge) and kge < SCA_KGE_FLOOR:
        obj += SCA_KGE_PENALTY * (SCA_KGE_FLOOR - kge)

    return obj


# ══════════════════════════════════════════════════════════════
# Single Evaluation (for DE)
# ══════════════════════════════════════════════════════════════

_eval_counter = [0]

def single_eval(x):
    """Evaluate one parameter set. Returns Phase 1 objective (minimize)."""
    param_names = list(PHASE1_PARAM_DEFS.keys())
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

        # ── 1. SCA RMSE (primary objective) ──
        sca_csv = os.path.join(eval_dir, 'sca_daily.csv')
        if not os.path.exists(sca_csv):
            try: shutil.rmtree(eval_dir)
            except: pass
            return 1e10

        sca_result = compute_full_year_sca_rmse(
            sca_csv, CALIB_YEARS[0], CALIB_YEARS[-1],
            SCA_CALIB_BANDS, MODIS_SCA_CLIM)

        if np.isnan(sca_result['rmse']):
            try: shutil.rmtree(eval_dir)
            except: pass
            return 1e10

        sca_rmse = sca_result['rmse']

        # ── 2. KGE (for soft floor check and diagnostics) ──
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

        # ── 3. Phase 1 objective ──
        obj = phase1_objective(sca_rmse, kge)

        elapsed = time.time() - t0

        # ── Log ──
        _eval_counter[0] += 1
        cnt = _eval_counter[0]

        flag = "**" if sca_rmse < 15.0 else ("++" if sca_rmse < 25.0 else ("+" if sca_rmse < 35.0 else "."))
        kge_str = f"KGE={kge:.3f}" if not np.isnan(kge) else "KGE=N/A"
        print(f"  [{cnt:4d} {flag}] SCA_RMSE={sca_rmse:.1f}% bias={sca_result['bias']:+.1f}% "
              f"{kge_str} r={r_val:.3f} Obj={obj:.2f} ({elapsed:.0f}s)", flush=True)

        # Save good results (SCA RMSE < 50%)
        if sca_rmse < 50.0:
            log_file = os.path.join(OUTPUT_DIR, 'r', 'pa_phase1.jsonl')
            record = {
                'timestamp': datetime.now().isoformat(),
                'sca_rmse': round(float(sca_rmse), 2),
                'sca_bias': round(float(sca_result['bias']), 2),
                'phase1_obj': round(float(obj), 2),
                'KGE': round(float(kge), 4) if not np.isnan(kge) else None,
                'r': round(float(r_val), 4) if not np.isnan(r_val) else None,
                'alpha': round(float(alpha_val), 4) if not np.isnan(alpha_val) else None,
                'beta': round(float(beta_val), 4) if not np.isnan(beta_val) else None,
                'Qs': round(float(qsim), 1) if not np.isnan(qsim) else None,
                'Qo': round(float(qobs), 1) if not np.isnan(qobs) else None,
                'band_rmse': sca_result.get('band_errors', {}),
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

def main(popsize=20, maxiter=50, workers=12, seed=42):
    run_start = datetime.now()
    print("=" * 70)
    print("  SPHY Phase 1: SCA-Only DE Calibration (Lutz 2016 Step 1)")
    print(f"  Model: {os.path.basename(MODEL_SCRIPT)}")
    print(f"  Base config: {os.path.basename(BASE_CONFIG)} (TPMFD, Tcorr=0)")
    print(f"  Years: {CALIB_YEARS} ({len(CALIB_YEARS)}yr eval, {SPINUP_YEARS}yr spinup)")
    print(f"  Params: {len(PHASE1_PARAM_DEFS)} free (snow+glacier only) [was 12, removed k_cold/f_refreeze]")
    print(f"  Fixed:  alphaGw={PHASE1_FIXED['alphaGw'][1]:.4f}, deltaGw={PHASE1_FIXED['deltaGw'][1]:.1f}, "
          f"K_eff={PHASE1_FIXED['K_eff'][1]:.2f}, kx={PHASE1_FIXED['kx'][1]:.2f}")
    print(f"         (alphaGw/deltaGw HARD-LOCKED from 90-run DE analysis)")
    print(f"         (K_eff/kx SOFT DEFAULTS — free in Phase 2 for flood tuning)")
    print(f"  Bounds:")
    for name, (sec, lo, hi, dflt) in PHASE1_PARAM_DEFS.items():
        print(f"    {name:>12s} [{lo:>6.3f}, {hi:>6.3f}]  default={dflt}")
    print(f"  SCA: threshold={SCA_THRESHOLD}mm, bands={SCA_CALIB_BANDS}")
    print(f"  Objective: min(SCA_RMSE), KGE floor={SCA_KGE_FLOOR}")
    print(f"  DE: popsize={popsize}, maxiter={maxiter}, workers={workers}")
    print(f"  Output: {OUTPUT_DIR}")
    print("=" * 70)

    # Parameter bounds
    param_names = list(PHASE1_PARAM_DEFS.keys())
    bounds = [(PHASE1_PARAM_DEFS[p][1], PHASE1_PARAM_DEFS[p][2]) for p in param_names]
    print(f"\n  Bounds: {len(bounds)} params")

    # Run DE
    print(f"\n{'─'*70}")
    print(f"  Starting Phase 1 DE (SCA-only)...")
    print(f"  PopSize={popsize}, MaxIter={maxiter}, Workers={workers}")
    print(f"  Max evals ≈ {popsize * (maxiter + 1)}")
    print(f"{'─'*70}\n")

    t_start = time.time()

    result = differential_evolution(
        single_eval,
        bounds,
        strategy='best1bin',
        maxiter=maxiter,
        popsize=popsize,
        tol=0.001,
        mutation=(0.5, 1.0),
        recombination=0.7,
        seed=seed,
        workers=workers,
        updating='deferred',
    )

    elapsed = time.time() - t_start
    print(f"\n{'─'*70}")
    print(f"  Phase 1 Complete!  Elapsed: {elapsed/60:.1f} min")
    print(f"  Best objective: {result.fun:.4f}")
    print(f"  Message: {result.message}")
    print(f"  NFE: {result.nfev}")
    print(f"{'─'*70}")

    # ── Best parameters ──
    best_params = {name: result.x[i] for i, name in enumerate(param_names)}
    print(f"\n  Best Parameters (Phase 1):")
    for name, val in best_params.items():
        lo, hi = PHASE1_PARAM_DEFS[name][1], PHASE1_PARAM_DEFS[name][2]
        dflt = PHASE1_PARAM_DEFS[name][3]
        marker = "←" if abs(val - lo) < 0.001 * (hi - lo) else ("→" if abs(val - hi) < 0.001 * (hi - lo) else " ")
        print(f"    {name:>12s}: {val:8.4f}  [{lo:.3f} {marker} {hi:.3f}]  default={dflt}")

    # ── Re-evaluate best with full diagnostics ──
    print(f"\n{'─'*70}")
    print(f"  Re-evaluating best parameters with diagnostic outputs...")
    print(f"{'─'*70}")

    best_dir = os.path.join(OUTPUT_DIR, 'r', 'best')
    os.makedirs(best_dir, exist_ok=True)

    # Build full param dict (phase1 params + fixed params)
    full_params = dict(best_params)
    for pname, (sec, val) in PHASE1_FIXED.items():
        full_params[pname] = val

    # Retry loop: transient failures can happen after parallel DE
    # (memory pressure, residual file locks, etc.)
    MAX_RETRIES = 3
    ok = False
    last_err = ""
    for attempt in range(1, MAX_RETRIES + 1):
        # Clean best_dir before each attempt (remove stale files)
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
            # Show last 300 chars of stderr for diagnosis
            short = err_text.strip()[-300:]
            print(f"  Stderr: ...{short}", flush=True)
        if attempt < MAX_RETRIES:
            import time as _time
            _time.sleep(5)

    if ok:
        sca_csv = os.path.join(best_dir, 'sca_daily.csv')
        if os.path.exists(sca_csv):
            sca_result = compute_full_year_sca_rmse(
                sca_csv, CALIB_YEARS[0], CALIB_YEARS[-1],
                SCA_CALIB_BANDS, MODIS_SCA_CLIM)

            # Also compute full KGE diagnostics
            sim_df = extract_discharge(best_dir, CALIB_YEARS)
            kge, r_val, alpha_val, beta_val = np.nan, np.nan, np.nan, np.nan
            qsim, qobs = np.nan, np.nan
            if not sim_df.empty:
                common = sim_df.index.intersection(OBSERVED.index)
                if len(common) >= 12:
                    s = sim_df.loc[common, 'Discharge'].values
                    o = OBSERVED.loc[common, 'Discharge'].values
                    kge, r_val, alpha_val, beta_val = calc_kge(s, o)
                    qsim, qobs = np.mean(s), np.mean(o)

            obj = phase1_objective(sca_result['rmse'], kge)

            print(f"\n  Best Model Diagnostics (Phase 1):")
            print(f"    SCA_RMSE  = {sca_result['rmse']:.2f}%")
            print(f"    SCA_Bias  = {sca_result['bias']:+.2f}%")
            for bi, be in sca_result.get('band_errors', {}).items():
                print(f"    Band {bi} RMSE = {be['rmse']:.2f}%, bias = {be['bias']:+.2f}%")
            print(f"    KGE       = {kge:.4f}" if not np.isnan(kge) else "    KGE       = N/A")
            if not np.isnan(r_val):
                print(f"    r         = {r_val:.4f}")
                print(f"    alpha     = {alpha_val:.4f}")
                print(f"    beta      = {beta_val:.4f}")
                print(f"    Qsim      = {qsim:.1f} m³/s")
                print(f"    Qobs      = {qobs:.1f} m³/s")
            print(f"    Phase1Obj = {obj:.2f}")

            # ── Monthly SCA error table ──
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

            # ── Save final result (for Phase 2 input) ──
            final_file = os.path.join(OUTPUT_DIR, 'r', 'best_phase1.json')
            final_result = {
                'phase': 1,
                'sca_rmse': round(float(sca_result['rmse']), 2),
                'sca_bias': round(float(sca_result['bias']), 2),
                'phase1_obj': round(float(obj), 2),
                'band_errors': sca_result.get('band_errors', {}),
                'KGE': round(float(kge), 4) if not np.isnan(kge) else None,
                'r': round(float(r_val), 4) if not np.isnan(r_val) else None,
                'alpha': round(float(alpha_val), 4) if not np.isnan(alpha_val) else None,
                'beta': round(float(beta_val), 4) if not np.isnan(beta_val) else None,
                'Qs': round(float(qsim), 1) if not np.isnan(qsim) else None,
                'Qo': round(float(qobs), 1) if not np.isnan(qobs) else None,
                'params': {k: round(float(v), 4) for k, v in best_params.items()},
                'fixed_params': {k: v[1] for k, v in PHASE1_FIXED.items()},
                'config': {
                    'n_params': len(PHASE1_PARAM_DEFS),
                    'calib_years': CALIB_YEARS,
                    'sca_threshold': SCA_THRESHOLD,
                    'sca_calib_bands': SCA_CALIB_BANDS,
                    'sca_kge_floor': SCA_KGE_FLOOR,
                    'params': {name: list(defn[:3]) for name, defn in PHASE1_PARAM_DEFS.items()},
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
            print(f"\n  Phase 1 result saved: {final_file}")
            print(f"  ⚠ Copy this file to Phase 2 for snow/glacier params!")
        else:
            print("  ERROR: sca_daily.csv not found in best run output!")
    else:
        print("  Best model re-run FAILED!")
        if last_err:
            print(f"  Last error: {last_err.strip()[-500:]}", flush=True)

    # ── Summary of good runs (this run only) ──
    log_file = os.path.join(OUTPUT_DIR, 'r', 'pa_phase1.jsonl')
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
            print(f"\n  Logged {len(records)} runs with SCA_RMSE<50% (this run)")
            best_sca = min(records, key=lambda r: r['sca_rmse'])
            best_obj = min(records, key=lambda r: r.get('phase1_obj', 999))
            print(f"  Best SCA:     RMSE={best_sca['sca_rmse']:.2f}%, "
                  f"KGE={best_sca.get('KGE', 'N/A')}")
            print(f"  Best Phase1:  Obj={best_obj.get('phase1_obj', 'N/A'):.2f}, "
                  f"RMSE={best_obj['sca_rmse']:.2f}%, "
                  f"KGE={best_obj.get('KGE', 'N/A')}")
        else:
            print(f"\n  ⚠ No valid runs this session (all evals failed or SCA_RMSE>=50%)")

    print(f"\n{'='*70}")
    print(f"  Phase 1 Complete!")
    print(f"  Total time: {elapsed/60:.1f} min")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"{'='*70}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='SPHY Phase 1: SCA-Only DE Calibration')
    parser.add_argument('--popsize', type=int, default=20, help='DE population size (default: 20)')
    parser.add_argument('--maxiter', type=int, default=50, help='DE max iterations (default: 50)')
    parser.add_argument('--workers', type=int, default=12, help='Parallel workers (default: 12)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    args = parser.parse_args()
    main(popsize=args.popsize, maxiter=args.maxiter, workers=args.workers, seed=args.seed)
