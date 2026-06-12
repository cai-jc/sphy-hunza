#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SPHY Phase 2: KGE-Only DE Calibration (Lutz 2016 Step 2)
=========================================================
Locks snow + glacier parameters from Phase 1 (SCA-optimized),
then calibrates baseflow + routing parameters against KGE.

Only 4 params are free:
  - alphaGw: baseflow recession coefficient
  - deltaGw: groundwater delay (days)
  - K_eff:    infiltration factor
  - kx:       routing recession coefficient

Snow/glacier params are loaded from Phase 1's best_phase1.json
and FROZEN during Phase 2 optimization.

References:
  - Lutz et al. (2016) PLoS ONE — step-wise calibration
  - Latif et al. (2020) — Hunza alphaGw range 0.003-0.005

Usage:
  python de_sca_v2_phase2.py --phase1-result D:/o/de_sca_v2_phase1/r/best_phase1.json
"""
import os, sys, time, json, uuid, configparser, subprocess, tempfile, shutil
import numpy as np
import pandas as pd
from datetime import datetime
from scipy.optimize import differential_evolution

# ══════════════════════════════════════════════════════════════
# Paths
# ══════════════════════════════════════════════════════════════

MODEL_SCRIPT = r"D:\claude\projects\sphy\calibration\sphy-claude-calibration\sphy_monthly.py"
BASE_CONFIG  = r"D:\claude\projects\sphy\calibration\sphy-claude-calibration\sphy_config_tpmfd.cfg"
OBS_FILE     = r"D:\sphy\sphy3.0\SPHY-3.0\4_UIB Data.xlsx"
OUTPUT_DIR   = r"D:\o\de_sca_v2_phase2"

# Default Phase 1 result (override with --phase1-result)
DEFAULT_PHASE1_RESULT = r"D:\o\de_sca_v2_phase1b\r\best_phase1.json"

# ── Calibration: same 4 years as Phase 1 ──
SPINUP_YEARS = 1
CALIB_YEARS  = [2001, 2002, 2003, 2004]

# ── SCA for diagnostic tracking (not in objective) ──
SCA_THRESHOLD   = 10.0
SCA_CALIB_BANDS = [2, 3]

MODIS_SCA_CLIM = np.array([
    [17.1, 14.2,  8.9,  4.8,  1.1,  0.3,  0.0,  0.0,  0.2,  0.7,  2.3,  8.8],
    [55.4, 55.2, 43.1, 32.4, 13.5,  5.0,  1.1,  0.7,  3.0,  6.6, 15.3, 38.9],
    [83.8, 86.8, 85.0, 81.0, 61.0, 40.2, 16.7, 10.0, 26.5, 46.6, 58.4, 75.9],
    [96.5, 97.9, 97.8, 97.1, 93.4, 84.1, 67.2, 60.6, 76.0, 88.3, 90.4, 94.0],
    [94.7, 97.5, 97.4, 95.4, 96.0, 95.5, 93.1, 91.4, 96.2, 94.4, 92.1, 91.6],
])

# ══════════════════════════════════════════════════════════════
# Phase 2: KGE-only params (4 free)
# Snow/glacier params from Phase 1 are FROZEN
# ══════════════════════════════════════════════════════════════

PHASE2_PARAM_DEFS = {
    # ── Groundwater (2) ──
    "alphaGw":   ("GROUNDW_PARS",  0.001, 0.050,  0.004),
    "deltaGw":   ("GROUNDW_PARS",  1.0,   30.0,   13.08),

    # ── Infiltration (1) ──
    "K_eff":     ("INFILTRATION",  0.5,   2.0,    1.72),

    # ── Routing (1) ──
    "kx":        ("ROUTING",       0.30,  0.98,   0.60),
}

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 't'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'e'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'r'), exist_ok=True)

# ══════════════════════════════════════════════════════════════
# Load Phase 1 Parameters (frozen snow/glacier)
# ══════════════════════════════════════════════════════════════

def load_phase1_params(phase1_json_path):
    """Load snow/glacier params from Phase 1 result JSON.

    Returns:
        frozen_params: dict of {name: value} from Phase 1
        phase1_info: dict of Phase 1 metadata
    """
    with open(phase1_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    frozen = data.get('params', {})
    phase1_info = {
        'sca_rmse': data.get('sca_rmse'),
        'phase1_obj': data.get('phase1_obj'),
        'phase1_kge': data.get('KGE'),
        'fixed_params': data.get('fixed_params', {}),
    }
    return frozen, phase1_info


# ══════════════════════════════════════════════════════════════
# Utility Functions (same as Phase 1)
# ══════════════════════════════════════════════════════════════

def read_tss_file(filepath):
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


def calc_kge(sim, obs, w_alpha=1.0):
    """Calculate KGE with optional alpha weighting.

    Standard KGE: w_alpha=1.0 (Gupta et al. 2009)
    KGE-2α: w_alpha=2.0 — penalizes variability deviation 2×, better for
             flood peak estimation (Mizukami et al. 2019, HESS)
    """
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
    kge = 1 - np.sqrt((r - 1)**2 + w_alpha*(alpha - 1)**2 + (beta - 1)**2)
    return kge, r, alpha, beta


def load_observed():
    obs = pd.read_excel(OBS_FILE, sheet_name='Streamflows')
    obs = obs[obs['Year / Month'].notna()].copy()
    obs['Date'] = pd.to_datetime(obs['Year / Month'])
    obs = obs.set_index('Date')
    obs['Discharge'] = pd.to_numeric(obs['Dainyor Br.'], errors='coerce')
    return obs[['Discharge']].dropna()


OBSERVED = load_observed()


def compute_sca_rmse_diagnostic(csv_path, start_year, end_year):
    """Compute SCA RMSE for diagnostic tracking (not in objective)."""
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

    all_errors = []
    for bi in SCA_CALIB_BANDS:
        if bi >= n_bands:
            continue
        for m in range(12):
            if not np.isnan(monthly_clim[bi, m]):
                all_errors.append(monthly_clim[bi, m] - MODIS_SCA_CLIM[bi, m])

    if not all_errors:
        return np.nan, np.nan

    errors_arr = np.array(all_errors)
    rmse = float(np.sqrt(np.mean(errors_arr ** 2)))
    bias = float(np.mean(errors_arr))
    return rmse, bias


# ══════════════════════════════════════════════════════════════
# Config & Model Runner
# ══════════════════════════════════════════════════════════════

def make_config(phase2_params, frozen_params, eval_dir):
    """Create config with Phase 1 frozen snow/glacier + Phase 2 params."""
    config = configparser.RawConfigParser()
    config.read(BASE_CONFIG, encoding='utf-8-sig')

    # Timing
    start_year = CALIB_YEARS[0] - SPINUP_YEARS
    end_year = CALIB_YEARS[-1]
    config.set('TIMING', 'startyear', str(start_year))
    config.set('TIMING', 'endyear', str(end_year))
    config.set('TIMING', 'spinupyears', str(SPINUP_YEARS))

    # Output dir — use forward slashes (PCRaster/GDAL on Windows needs them)
    p = eval_dir.replace('\\', '/')
    if not p.endswith('/'):
        p += '/'
    if not config.has_section('DIRS'):
        config.add_section('DIRS')
    config.set('DIRS', 'outputdir', p)

    # Reporting
    if not config.has_section('REPORTING'):
        config.add_section('REPORTING')
    config.set('REPORTING', 'reptab', 'reporting_qall.csv')

    # Climate: Tcorr=0
    if not config.has_section('CLIMATE'):
        config.add_section('CLIMATE')
    config.set('CLIMATE', 'Tcorr_monthly', '0,0,0,0,0,0,0,0,0,0,0,0')
    config.set('CLIMATE', 'Tcorr_scale', '0.0')
    config.set('CLIMATE', 'Tcorr_fact', '0.0')

    # SCA: enabled for diagnostic tracking
    if not config.has_section('SCA'):
        config.add_section('SCA')
    config.set('SCA', 'sca_flag', '1')
    config.set('SCA', 'sca_threshold', str(SCA_THRESHOLD))
    config.set('SCA', 'sca_weight', '0.3')
    config.set('SCA', 'sca_bands', ','.join(str(b) for b in SCA_CALIB_BANDS))

    # ── Set FROZEN Phase 1 parameters (snow + glacier) ──
    frozen_sections = {
        "TCrit":      "SNOW",
        "DDFS":       "SNOW",
        "SnowSC":     "SNOW",
        "SnowF":      "SNOW",
        "DDFG":       "GLACIER",
        "DDFDG":      "GLACIER",
        "SRFG":       "GLACIER",
        "SRFDG":      "GLACIER",
        "TT":         "GLACIER",
        "k_cold":     "GLACIER",
        "f_refreeze": "GLACIER",
        "GlacF":      "GLACIER",
    }
    for pname, section in frozen_sections.items():
        if pname in frozen_params:
            if not config.has_section(section):
                config.add_section(section)
            config.set(section, pname.lower(), str(frozen_params[pname]))

    # ── Set Phase 2 (free) parameters ──
    for pname, val in phase2_params.items():
        if pname in PHASE2_PARAM_DEFS:
            section = PHASE2_PARAM_DEFS[pname][0]
        else:
            continue
        if not config.has_section(section):
            config.add_section(section)
        config.set(section, pname.lower(), str(val))

    # Write config
    fd, cfg_path = tempfile.mkstemp(dir=os.path.join(OUTPUT_DIR, 't'),
                                     prefix='p2_', suffix='.cfg')
    os.close(fd)
    with open(cfg_path, 'w', encoding='utf-8') as f:
        config.write(f)
    return cfg_path


def run_sphy(cfg_path, eval_dir):
    """Run SPHY in isolated cwd=eval_dir to prevent TSS race conditions."""
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    try:
        cmd = [sys.executable, '-u', MODEL_SCRIPT, cfg_path, eval_dir]
        result = subprocess.run(cmd, check=False, capture_output=True,
                                timeout=1200, creationflags=creationflags,
                                cwd=eval_dir)
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False


def extract_discharge(eval_dir, years):
    ts, vals = read_tss_file(os.path.join(eval_dir, 'QAllDTS.tss'))
    if ts is None or vals is None:
        return pd.DataFrame()
    discharge = vals[:, 0] if vals.shape[1] >= 1 else vals.flatten()
    start_date = pd.Timestamp(f'{years[0] - SPINUP_YEARS}-01-01')
    df = pd.DataFrame({'Discharge': discharge})
    df.index = pd.date_range(start=start_date, periods=len(df), freq='D')
    df = df[df.index.year.isin(years)]
    # Resample to monthly mean (OBSERVED is monthly)
    df = df.resample('ME').mean()
    return df


# ══════════════════════════════════════════════════════════════
# Phase 2 Objective: Maximize KGE-2α (minimize 1-KGE-2α)
# KGE-2α penalizes variability (α) deviation 2× more than standard KGE,
# suppressing the model's tendency to smooth hydrograph peaks via high kx.
# Reference: Mizukami et al. (2019), HESS 23, 2601–2614.
# ══════════════════════════════════════════════════════════════

def phase2_objective(kge):
    """Phase 2 objective: minimize (1 - KGE-2α)."""
    return 1.0 - kge


# ══════════════════════════════════════════════════════════════
# Single Evaluation
# ══════════════════════════════════════════════════════════════

_eval_counter = [0]

def single_eval(x, frozen_params):
    """Evaluate one parameter set. Returns (1 - KGE) for minimization.

    Args:
        x: Parameter vector for Phase 2 (alphaGw, deltaGw, K_eff, kx)
        frozen_params: Dict of frozen Phase 1 parameters (passed via DE args)
    """
    param_names = list(PHASE2_PARAM_DEFS.keys())
    param_dict = {name: x[i] for i, name in enumerate(param_names)}

    eval_dir = os.path.join(OUTPUT_DIR, 'e', uuid.uuid4().hex[:6])
    os.makedirs(eval_dir, exist_ok=True)

    t0 = time.time()
    try:
        cfg_path = make_config(param_dict, frozen_params, eval_dir)
        ok = run_sphy(cfg_path, eval_dir)

        try: os.remove(cfg_path)
        except: pass

        if not ok:
            try: shutil.rmtree(eval_dir)
            except: pass
            return 1e10

        # ── 1. KGE (primary objective) ──
        sim_df = extract_discharge(eval_dir, CALIB_YEARS)
        if sim_df.empty or len(sim_df) < 12:
            try: shutil.rmtree(eval_dir)
            except: pass
            return 1e10

        common = sim_df.index.intersection(OBSERVED.index)
        if len(common) < 12:
            try: shutil.rmtree(eval_dir)
            except: pass
            return 1e10

        s = sim_df.loc[common, 'Discharge'].values
        o = OBSERVED.loc[common, 'Discharge'].values
        kge, r_val, alpha_val, beta_val = calc_kge(s, o, w_alpha=2.0)

        if np.isnan(kge):
            try: shutil.rmtree(eval_dir)
            except: pass
            return 1e10

        # ── 2. SCA RMSE (diagnostic only, not in objective) ──
        sca_csv = os.path.join(eval_dir, 'sca_daily.csv')
        sca_rmse = np.nan
        sca_bias = np.nan
        if os.path.exists(sca_csv):
            sca_rmse, sca_bias = compute_sca_rmse_diagnostic(
                sca_csv, CALIB_YEARS[0], CALIB_YEARS[-1])

        # ── 3. Phase 2 objective: minimize (1-KGE) ──
        obj = phase2_objective(kge)

        elapsed = time.time() - t0

        # ── Log ──
        _eval_counter[0] += 1
        cnt = _eval_counter[0]

        flag = "**" if kge > 0.70 else ("++" if kge > 0.60 else ("+" if kge > 0.45 else "."))
        sca_str = f"SCA={sca_rmse:.1f}%" if not np.isnan(sca_rmse) else "SCA=N/A"
        print(f"  [{cnt:4d} {flag}] KGE2α={kge:.4f} r={r_val:.3f} α={alpha_val:.3f} β={beta_val:.3f} "
              f"{sca_str} Obj={obj:.4f} ({elapsed:.0f}s)", flush=True)

        # Save good results (KGE-2α thresholds lowered vs standard KGE)
        if kge > 0.45:
            log_file = os.path.join(OUTPUT_DIR, 'r', 'pa_phase2.jsonl')
            record = {
                'timestamp': datetime.now().isoformat(),
                'KGE2α': round(float(kge), 4),
                'KGE_variant': 'KGE-2α (w_alpha=2.0, Mizukami 2019)',
                'r': round(float(r_val), 4),
                'alpha': round(float(alpha_val), 4),
                'beta': round(float(beta_val), 4),
                'sca_rmse': round(float(sca_rmse), 2) if not np.isnan(sca_rmse) else None,
                'sca_bias': round(float(sca_bias), 2) if not np.isnan(sca_bias) else None,
                'phase2_obj': round(float(obj), 4),
                'Qs': round(float(np.mean(s)), 1),
                'Qo': round(float(np.mean(o)), 1),
                'params': {k: round(float(v), 4) for k, v in param_dict.items()},
            }
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')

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

def main(popsize=12, maxiter=25, workers=12, seed=42, phase1_result=None):
    # Load Phase 1 result
    p1_path = phase1_result or DEFAULT_PHASE1_RESULT
    if not os.path.exists(p1_path):
        print(f"ERROR: Phase 1 result not found: {p1_path}")
        print(f"  Run de_sca_v2_phase1.py first, or specify path with --phase1-result")
        sys.exit(1)

    frozen, p1_info = load_phase1_params(p1_path)

    print("=" * 70)
    print("  SPHY Phase 2: KGE-2α DE Calibration (Lutz 2016 Step 2 + Mizukami 2019)")
    print(f"  Model: {os.path.basename(MODEL_SCRIPT)}")
    print(f"  Base config: {os.path.basename(BASE_CONFIG)} (TPMFD, Tcorr=0)")
    print(f"  Years: {CALIB_YEARS} ({len(CALIB_YEARS)}yr eval, {SPINUP_YEARS}yr spinup)")
    print(f"  Phase 1 result: {p1_path}")
    print(f"    Phase 1 SCA RMSE: {p1_info.get('sca_rmse', 'N/A')}%")
    print(f"    Phase 1 KGE:      {p1_info.get('phase1_kge', 'N/A')}")
    print(f"  Frozen params (from Phase 1): {len(frozen)} snow+glacier")
    for name, val in sorted(frozen.items()):
        print(f"    {name:>12s}: {val:8.4f}")
    print(f"  Free params (Phase 2): {len(PHASE2_PARAM_DEFS)} baseflow+routing")
    print(f"  Bounds:")
    for name, (sec, lo, hi, dflt) in PHASE2_PARAM_DEFS.items():
        print(f"    {name:>12s} [{lo:>6.3f}, {hi:>6.3f}]  default={dflt}")
    print(f"  DE: popsize={popsize}, maxiter={maxiter}, workers={workers}")
    print(f"  Output: {OUTPUT_DIR}")
    print("=" * 70)

    param_names = list(PHASE2_PARAM_DEFS.keys())
    bounds = [(PHASE2_PARAM_DEFS[p][1], PHASE2_PARAM_DEFS[p][2]) for p in param_names]

    print(f"\n{'─'*70}")
    print(f"  Starting Phase 2 DE (KGE-2α, w_alpha=2.0)...")
    print(f"  PopSize={popsize}, MaxIter={maxiter}, Workers={workers}")
    print(f"  Max evals ≈ {popsize * (maxiter + 1)}")
    print(f"{'─'*70}\n")

    t_start = time.time()

    result = differential_evolution(
        single_eval,
        bounds,
        args=(frozen,),
        strategy='best1bin',
        maxiter=maxiter,
        popsize=popsize,
        tol=0.0005,
        mutation=(0.5, 1.0),
        recombination=0.7,
        seed=seed,
        workers=workers,
        updating='deferred',
    )

    elapsed = time.time() - t_start
    print(f"\n{'─'*70}")
    print(f"  Phase 2 Complete!  Elapsed: {elapsed/60:.1f} min")
    print(f"  Best objective: {result.fun:.6f}")
    print(f"  Best KGE-2α:   {1 - result.fun:.4f}")
    print(f"  Message: {result.message}")
    print(f"  NFE: {result.nfev}")
    print(f"{'─'*70}")

    # ── Best parameters ──
    best_params = {name: result.x[i] for i, name in enumerate(param_names)}
    print(f"\n  Best Phase 2 Parameters (baseflow+routing):")
    for name, val in best_params.items():
        lo, hi = PHASE2_PARAM_DEFS[name][1], PHASE2_PARAM_DEFS[name][2]
        dflt = PHASE2_PARAM_DEFS[name][3]
        marker = "←" if abs(val - lo) < 0.001 * (hi - lo) else ("→" if abs(val - hi) < 0.001 * (hi - lo) else " ")
        print(f"    {name:>12s}: {val:8.4f}  [{lo:.3f} {marker} {hi:.3f}]  default={dflt}")

    # ── Re-evaluate best with full diagnostics ──
    print(f"\n{'─'*70}")
    print(f"  Re-evaluating best parameters with diagnostic outputs...")
    print(f"{'─'*70}")

    best_dir = os.path.join(OUTPUT_DIR, 'r', 'best')
    os.makedirs(best_dir, exist_ok=True)

    cfg_path = make_config(best_params, frozen, best_dir)
    ok = run_sphy(cfg_path, best_dir)
    try: os.remove(cfg_path)
    except: pass

    if ok:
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

        # SCA diagnostic
        sca_csv = os.path.join(best_dir, 'sca_daily.csv')
        sca_rmse, sca_bias = np.nan, np.nan
        if os.path.exists(sca_csv):
            sca_rmse, sca_bias = compute_sca_rmse_diagnostic(
                sca_csv, CALIB_YEARS[0], CALIB_YEARS[-1])

        obj = phase2_objective(kge) if not np.isnan(kge) else np.nan

        print(f"\n  Best Model Diagnostics (Phase 2):")
        print(f"    KGE       = {kge:.4f}")
        print(f"    r         = {r_val:.4f}")
        print(f"    alpha     = {alpha_val:.4f}")
        print(f"    beta      = {beta_val:.4f}")
        print(f"    Qsim      = {qsim:.1f} m³/s")
        print(f"    Qobs      = {qobs:.1f} m³/s")
        print(f"    SCA_RMSE  = {sca_rmse:.2f}%" if not np.isnan(sca_rmse) else "    SCA_RMSE  = N/A")
        print(f"    SCA_Bias  = {sca_bias:+.2f}%" if not np.isnan(sca_bias) else "")
        print(f"    Phase2Obj = {obj:.4f}")

        # Compute seasonal KGE
        if not sim_df.empty:
            print(f"\n  Seasonal KGE:")
            seasonal = {
                'MAM': [3, 4, 5], 'JJA': [6, 7, 8],
                'SON': [9, 10, 11], 'DJF': [12, 1, 2],
            }
            for sname, months in seasonal.items():
                idx = common.month.isin(months)
                if idx.sum() > 10:
                    sk, sr, sa, sb = calc_kge(s[idx], o[idx])
                    if not np.isnan(sk):
                        print(f"    {sname}: KGE={sk:.4f} r={sr:.3f} α={sa:.3f} β={sb:.3f}")

        # ── Complete parameter set (Phase 1 frozen + Phase 2 optimized) ──
        complete_params = {}
        complete_params.update(frozen)
        complete_params.update(best_params)

        # ── Save final result ──
        final_file = os.path.join(OUTPUT_DIR, 'r', 'best_phase2.json')
        final_result = {
            'phase': 2,
            'KGE': round(float(kge), 4),
            'r': round(float(r_val), 4),
            'alpha': round(float(alpha_val), 4),
            'beta': round(float(beta_val), 4),
            'sca_rmse': round(float(sca_rmse), 2) if not np.isnan(sca_rmse) else None,
            'sca_bias': round(float(sca_bias), 2) if not np.isnan(sca_bias) else None,
            'phase2_obj': round(float(obj), 4),
            'Qs': round(float(qsim), 1),
            'Qo': round(float(qobs), 1),
            'params': {k: round(float(v), 4) for k, v in complete_params.items()},
            'frozen_from_phase1': {k: round(float(v), 4) for k, v in frozen.items()},
            'phase2_optimized': {k: round(float(v), 4) for k, v in best_params.items()},
            'phase1_info': p1_info,
            'config': {
                'n_free_params': len(PHASE2_PARAM_DEFS),
                'calib_years': CALIB_YEARS,
                'phase1_result': p1_path,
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
        print(f"\n  Phase 2 result saved: {final_file}")
        print(f"\n  ╔══════════════════════════════════════════════════════╗")
        print(f"  ║  COMPLETE PARAMETER SET (Phase 1 + Phase 2)       ║")
        print(f"  ╠══════════════════════════════════════════════════════╣")
        for name, val in sorted(complete_params.items()):
            print(f"  ║  {name:>12s}: {val:12.4f}                         ║")
        print(f"  ╚══════════════════════════════════════════════════════╝")
    else:
        print("  Best model re-run FAILED!")

    # ── Summary ──
    log_file = os.path.join(OUTPUT_DIR, 'r', 'pa_phase2.jsonl')
    if os.path.exists(log_file):
        records = []
        with open(log_file, 'r', encoding='utf-8') as f:
            for line in f:
                try: records.append(json.loads(line.strip()))
                except: pass
        if records:
            print(f"\n  Logged {len(records)} runs with KGE>0.50")
            best_kge = max(records, key=lambda r: r['KGE'])
            best_obj = min(records, key=lambda r: r.get('phase2_obj', 999))
            print(f"  Best KGE:  {best_kge['KGE']:.4f}, alpha={best_kge['alpha']:.3f}, "
                  f"beta={best_kge['beta']:.3f}, SCA={best_kge.get('sca_rmse', 'N/A')}")
            print(f"  Best Obj:  {best_obj.get('phase2_obj', 'N/A')}, "
                  f"KGE={best_obj['KGE']:.4f}")

    print(f"\n{'='*70}")
    print(f"  Phase 2 Complete!")
    print(f"  Total time: {elapsed/60:.1f} min")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"{'='*70}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='SPHY Phase 2: KGE-Only DE Calibration')
    parser.add_argument('--phase1-result', type=str, default=None,
                        help='Path to Phase 1 best_phase1.json')
    parser.add_argument('--popsize', type=int, default=12, help='DE population size (default: 12)')
    parser.add_argument('--maxiter', type=int, default=25, help='DE max iterations (default: 25)')
    parser.add_argument('--workers', type=int, default=12, help='Parallel workers (default: 12)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    args = parser.parse_args()
    main(popsize=args.popsize, maxiter=args.maxiter, workers=args.workers, seed=args.seed,
         phase1_result=args.phase1_result)
