#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SPHY Flood-Focused DE Calibration — v2
=======================================
DE calibration targeting flood peak accuracy and timing, NO SCA.

Design:
  - Calibration: 2008 spinup -> 2009-2012 (4 years)
  - Data: TPMFD Temp (2000-2019) + TPMFD Precip (2000-2023) + SW ON, Pcorr=1.0
  - 17 free parameters: 4 snow + 8 glacier + 2 GW + 1 infil + 1 routing + 1 Tcorr
  - Objective: -KGE + w_peak*|beta_AMS-1| + w_timing*PeakDayPenalty

Peak timing penalty: for each year's annual maximum month, the absolute
difference between sim and obs peak MONTH. This penalizes phase shifts
in the seasonal cycle (e.g., peak occurring 2 months late).

AMS bias: mean(sim_annual_max) / mean(obs_annual_max) — penalizes
systematic over/under-estimation of flood magnitudes.

Based on de_consolidated_v1.py structure, adapted for:
  - 2009-2012 calibration (4 years, TPMFD unified source)
  - No SCA (user confirmed SCA differences are minimal)
  - Flood peak timing + magnitude focus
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
BASE_CONFIG  = r"D:\claude\projects\sphy\calibration\sphy-claude-calibration\sphy_config_tpmfd_rad1.cfg"
OBS_FILE     = r"D:\claude\projects\sphy\calibration\obs_dainyor.csv"
OUTPUT_DIR   = r"D:\o\de_flood_v3"

# ── Calibration: 2008 spinup -> 2009-2012 eval (4 years) ──
SPINUP_YEARS = 1
CALIB_YEARS  = [2009, 2010, 2011, 2012]

# ── Composite objective weights ──
PEAK_WEIGHT    = 0.3    # w_peak: |beta_AMS - 1|
TIMING_WEIGHT  = 0.1    # w_timing: peak month offset penalty
# PeakDayPenalty = mean_abs_month_offset / 6 (normalized to [0,1])
# where month_offset = |sim_peak_month - obs_peak_month|, max 6 months

# ══════════════════════════════════════════════════════════════
# Parameter Definitions — 17 free parameters
# Trefreeze merged with TCrit (snow.py L131: self.Trefreeze = self.Tcrit)
# k_cold, f_refreeze RESTORED — cold content critical for TPMFD timing
# Tcorr_fact added — uniform temperature correction to fix cold bias
# ══════════════════════════════════════════════════════════════
PARAM_DEFS = {
    # ── Snow (4) ──
    # TCrit: precip phase threshold. Extended upper bound for warm-mode calibration
    #        (TPMFD cold bias may push TCrit higher to avoid all-snow bias).
    "TCrit":      ("SNOW",         -2.5,   3.0,   -0.5),
    # DDFS: snow degree-day factor. Widened upper bound — V7 TPMFD needed 10.
    "DDFS":       ("SNOW",          1.5,  10.0,    5.0),
    # SnowSC: snow water storage capacity fraction. V7 needed 0.02 — lower bound
    #         must be << 0.10 to avoid locking away meltwater in cold, deep snowpack.
    "SnowSC":     ("SNOW",          0.01,  0.50,   0.25),
    "SnowF":      ("SNOW",          0.05,  0.50,   0.16),

    # ── Glacier (8) ──
    # DDFG: clean-ice DDF. V7 needed 18 but that was extreme; cap at 10.
    "DDFG":       ("GLACIER",       1.0,  10.0,    4.0),
    # DDFDG: debris-ice DDF. Typically ≤ clean-ice DDF; cap at 5.
    "DDFDG":      ("GLACIER",       0.3,   5.0,    1.5),
    # SRFG/SRFDG: shortwave radiation factors for clean/debris ice.
    "SRFG":       ("GLACIER",       0.3,   4.0,    1.0),
    "SRFDG":      ("GLACIER",       0.1,   3.0,    0.6),
    # TT: melt threshold. V7 needed -5 for TPMFD; extended to [-6, 3].
    "TT":         ("GLACIER",      -6.0,   3.0,    0.0),
    "GlacF":      ("GLACIER",       0.25,  0.70,   0.50),
    # k_cold: cold content coefficient (Hock 2005). V7/S6/S7 optimal ~0.14.
    #         Buffers spring melt onset; k_cold=0 → 500 m³/s premature release.
    "k_cold":     ("GLACIER",       0.0,   0.5,    0.1),
    # f_refreeze: internal refreeze fraction. V7/S6/S7 optimal ~0.4.
    "f_refreeze": ("GLACIER",       0.0,   0.8,    0.3),

    # ── Groundwater (2) ──
    # alphaGw: literature consensus 0.003–0.005 for Hunza/UIB. Upper bound
    #          tightened to 0.03 (Latif 2020: 0.003; Lutz 2016: 0.005).
    "alphaGw":    ("GROUNDW_PARS",  0.001,  0.030,  0.004),
    # deltaGw: widened to [1, 60] per S6/S7 experience. V7 optimum=13 d.
    "deltaGw":    ("GROUNDW_PARS",  1.0,   60.0,   10.0),

    # ── Infiltration (1) ──
    "K_eff":      ("INFILTRATION",  0.3,   2.5,    1.72),

    # ── Routing (1) ──
    "kx":         ("ROUTING",       0.75,  0.98,   0.85),

    # ── Temperature Correction (1) ──
    # Uniform temperature offset. Flood DE diagnosis: Tcorr=0 is root cause of
    # β=0.64 and TimOff=1.2mo (cold bias → late melt → wrong peak timing).
    "Tcorr_fact": ("CLIMATE",       0.0,   6.0,    2.0),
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
            f.readline(); f.readline()
            for _ in range(num_loc):
                pos = f.tell()
                line = f.readline().strip()
                if not line or line.replace('.','').replace('e','').replace('+','').replace('-','').split()[0].isdigit():
                    f.seek(pos); break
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
    """Annual Maximum Series bias: beta_AMS = mean(Q_sim_AMS) / mean(Q_obs_AMS)."""
    sim_ams = sim_monthly.resample('YE').max()
    obs_ams = obs_monthly.resample('YE').max()
    common = sim_ams.index.intersection(obs_ams.index)
    if len(common) < 2:
        return np.nan, np.nan
    s = sim_ams.loc[common].values.flatten()
    o = obs_ams.loc[common].values.flatten()
    mask = ~(np.isnan(s) | np.isnan(o))
    if sum(mask) < 2:
        return np.nan, np.nan
    beta_ams = float(np.mean(s[mask]) / np.mean(o[mask]))
    return beta_ams, len(common)

def calc_peak_timing_penalty(sim_monthly, obs_monthly):
    """Peak timing penalty based on month offset of annual maxima.

    For each year, find the MONTH of annual max flow in sim vs obs.
    Penalty = mean(|month_offset|) / 6, normalized to [0, 1].
    A 1-month offset = 0.17, 3-month offset = 0.50, 6-month offset = 1.0.

    Returns: (penalty, mean_offset_months, n_years, yearly_offsets_dict)
    """
    sim_ams = sim_monthly.resample('YE').max()
    obs_ams = obs_monthly.resample('YE').max()

    common_years = sorted(set(sim_ams.index.year) & set(obs_ams.index.year))

    offsets = []
    yearly = {}
    for yr in common_years:
        # Find the month of the max value for this year
        sim_yr = sim_monthly[sim_monthly.index.year == yr]
        obs_yr = obs_monthly[obs_monthly.index.year == yr]

        if len(sim_yr) < 3 or len(obs_yr) < 3:
            continue

        # Handle both Series and DataFrame input
        sim_vals = sim_yr['Discharge'] if hasattr(sim_yr, 'columns') else sim_yr
        obs_vals = obs_yr['Discharge'] if hasattr(obs_yr, 'columns') else obs_yr
        sim_peak_month = sim_vals.idxmax().month
        obs_peak_month = obs_vals.idxmax().month

        offset = abs(sim_peak_month - obs_peak_month)
        # Circular: if offset > 6, use 12 - offset
        if offset > 6:
            offset = 12 - offset

        offsets.append(offset)
        yearly[yr] = {'sim_peak_month': sim_peak_month, 'obs_peak_month': obs_peak_month, 'offset': offset}

    if not offsets:
        return np.nan, np.nan, 0, {}

    mean_offset = np.mean(offsets)
    penalty = mean_offset / 6.0  # normalize to [0, 1]
    return penalty, mean_offset, len(offsets), yearly

def load_observed():
    """Load observed daily discharge from CSV (pre-converted from Excel)."""
    obs = pd.read_csv(OBS_FILE, index_col=0, parse_dates=True)
    return obs

OBSERVED = load_observed()

# ══════════════════════════════════════════════════════════════
# Composite Objective
# ══════════════════════════════════════════════════════════════

def composite_objective(kge, beta_ams, timing_penalty):
    """Flood-focused composite objective (minimize).

    obj = -KGE + w_peak * |beta_AMS - 1| + w_timing * PeakTimingPenalty

    -KGE:      primary driver (timing, variability, bias)
    PeakBias:  penalizes systematic flood magnitude error
    Timing:    penalizes seasonal phase shift of annual peaks
    """
    obj = -kge if not np.isnan(kge) else 10.0
    if not np.isnan(beta_ams):
        obj += PEAK_WEIGHT * abs(beta_ams - 1.0)
    if not np.isnan(timing_penalty):
        obj += TIMING_WEIGHT * timing_penalty
    return obj

# ══════════════════════════════════════════════════════════════
# Config & Model Runner
# ══════════════════════════════════════════════════════════════

def make_config(param_values, eval_dir):
    """Create config with TPMFD temp + TPMFD precip + SW ON, SCA OFF."""
    config = configparser.RawConfigParser()
    config.read(BASE_CONFIG, encoding='utf-8-sig')

    # Timing
    start_year = CALIB_YEARS[0] - SPINUP_YEARS
    end_year   = CALIB_YEARS[-1]
    for key, val in [
        ('startyear', start_year), ('startmonth', 1), ('startday', 1),
        ('endyear', end_year), ('endmonth', 12), ('endday', 31),
        ('startmonth_timestep1', 1),
        ('startday_timestep1', 1),
    ]:
        # NOTE: do NOT override startyear_timestep1 — must keep base config value
        # (2000 for ERA5 data) for correct PCRaster time index mapping.
        config.set('TIMING', key, str(val))
    config.set('TIMING', 'spinupyears', str(SPINUP_YEARS))

    # Output dir
    p = eval_dir.replace('\\', '/')
    if not p.endswith('/'):
        p += '/'
    if not config.has_section('DIRS'):
        config.add_section('DIRS')
    config.set('DIRS', 'outputdir', p)

    # Temperature correction: Tcorr_fact calibrated, monthly/scale fixed to 0
    if not config.has_section('CLIMATE'):
        config.add_section('CLIMATE')
    config.set('CLIMATE', 'tcorr_monthly', '0,0,0,0,0,0,0,0,0,0,0,0')
    config.set('CLIMATE', 'tcorr_scale', '0.0')
    # tcorr_fact is set by param loop below (NOT hardcoded here)
    # Pcorr_fact = uniform 1.0 map: disables precipitation correction
    # Must be a PCRaster map (not float) — PCRaster doesn't support map/float division
    config.set('CLIMATE', 'pcorr_fact', 'pcorr_1.0.map')

    # TPMFD precipitation (2000-2023, unified with temperature source)
    config.set('CLIMATE', 'precnetcdf',
               r'D:\sphy\sphy3.0\SPHY-3.0\inputs\force\prcp_daily_TPMFD_2000_2023_hunza.nc')
    config.set('CLIMATE', 'precnetcdfinput',
               'tp,longitude,latitude,linear,1,epsg:4326,epsg:32643')

    # SW radiation ON (force/sw relative path)
    config.set('CLIMATE', 'sw', 'force/sw')
    config.set('CLIMATE', 'swnetcdfflag', '0')

    # Disable heavy CSV output for DE speed
    if not config.has_section('REPORTING'):
        config.add_section('REPORTING')
    config.set('REPORTING', 'mm_rep_flag', '0')
    config.set('REPORTING', 'qtot_mm_flag', '0')
    config.set('REPORTING', 'qsnow_mm_flag', '0')
    config.set('REPORTING', 'qrootr_mm_flag', '0')
    config.set('REPORTING', 'qrootd_mm_flag', '0')
    config.set('REPORTING', 'qrain_mm_flag', '0')
    config.set('REPORTING', 'gmelt_mm_flag', '0')
    config.set('REPORTING', 'qglac_mm_flag', '0')
    config.set('REPORTING', 'qbase_mm_flag', '0')

    # SCA OFF
    if not config.has_section('SCA'):
        config.add_section('SCA')
    config.set('SCA', 'sca_flag', '0')

    # Set all 14 parameters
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
                                     prefix='df_', suffix='.cfg')
    os.close(fd)
    with open(cfg_path, 'w', encoding='utf-8') as f:
        config.write(f)
    return cfg_path

def run_sphy(cfg_path, eval_dir, capture_errors=False):
    """Run SPHY consolidated model via wrapper, return (success, stderr).

    The consolidated wrapper (run_sphy_consolidated.py) handles
    sys.path and cwd internally. Uses DEVNULL for stdout to avoid
    memory buildup from reader threads when running parallel SPHY processes.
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
    """Extract monthly-mean discharge from QAllDTS.tss."""
    ts, vals = read_tss_file(os.path.join(eval_dir, 'QAllDTS.tss'))
    if ts is None or vals is None:
        return pd.DataFrame()
    discharge = vals[:, 0] if vals.shape[1] >= 1 else vals.flatten()
    start_year = years[0] - SPINUP_YEARS
    start_date = pd.Timestamp(f'{start_year}-01-01')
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

        # 1. KGE (primary driver)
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

        # 2. AMS bias (flood magnitude)
        if not sim_df.empty and len(sim_df) >= 12:
            common = sim_df.index.intersection(OBSERVED.index)
            beta_ams, n_ams = calc_ams_bias(
                sim_df.loc[common, 'Discharge'],
                OBSERVED.loc[common, 'Discharge'])
        else:
            beta_ams, n_ams = np.nan, 0

        # 3. Peak timing penalty (flood phase)
        if not sim_df.empty and len(sim_df) >= 12:
            common = sim_df.index.intersection(OBSERVED.index)
            timing_penalty, mean_offset, n_timing, yearly_offsets = calc_peak_timing_penalty(
                sim_df.loc[common, 'Discharge'],
                OBSERVED.loc[common, 'Discharge'])
        else:
            timing_penalty, mean_offset, n_timing = np.nan, np.nan, 0

        # 4. Composite objective
        obj = composite_objective(kge, beta_ams, timing_penalty)

        elapsed = time.time() - t0

        # Log
        _eval_counter[0] += 1
        cnt = _eval_counter[0]

        flag = "**" if kge > 0.70 else ("++" if kge > 0.50 else ("+" if kge > 0.30 else "."))
        ams_str = f"betaAMS={beta_ams:.3f}" if not np.isnan(beta_ams) else "betaAMS=N/A"
        tim_str = f"TimOff={mean_offset:.1f}mo" if not np.isnan(mean_offset) else "TimOff=N/A"
        print(f"  [{cnt:4d} {flag}] KGE={kge:.4f} r={r_val:.3f} a={alpha_val:.3f} b={beta_val:.3f} "
              f"{ams_str} {tim_str} Obj={obj:.4f} ({elapsed:.0f}s)", flush=True)

        # Save good runs
        if kge > 0.50:
            log_file = os.path.join(OUTPUT_DIR, 'r', 'pa_flood.jsonl')
            record = {
                'timestamp': datetime.now().isoformat(),
                'KGE': round(float(kge), 4),
                'r': round(float(r_val), 4) if not np.isnan(r_val) else None,
                'alpha': round(float(alpha_val), 4) if not np.isnan(alpha_val) else None,
                'beta': round(float(beta_val), 4) if not np.isnan(beta_val) else None,
                'Qs': round(float(qsim), 1) if not np.isnan(qsim) else None,
                'Qo': round(float(qobs), 1) if not np.isnan(qobs) else None,
                'beta_ams': round(float(beta_ams), 4) if not np.isnan(beta_ams) else None,
                'timing_offset_months': round(float(mean_offset), 1) if not np.isnan(mean_offset) else None,
                'composite_obj': round(float(obj), 4),
                'yearly_offsets': yearly_offsets if yearly_offsets else {},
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

    print("=" * 70)
    print("  SPHY Flood-Focused DE Calibration — v2")
    print(f"  Model:  consolidated 3.1.1 + Hock radiation")
    print(f"  Data:   TPMFD Temp + TPMFD Precip + SW ON (unified)")
    print(f"  Years:  {CALIB_YEARS} ({len(CALIB_YEARS)}yr eval, {SPINUP_YEARS}yr spinup)")
    print(f"  Params: {len(PARAM_DEFS)} free")
    print(f"  Objective: -KGE + {PEAK_WEIGHT}*|betaAMS-1| + {TIMING_WEIGHT}*PeakTimingPenalty")
    print(f"  SCA:     OFF (per user request)")
    print(f"  DE:      strategy=rand1bin, popsize={popsize}, maxiter={maxiter}, workers={workers}")
    print(f"  Output:  {OUTPUT_DIR}")
    print(f"  Bounds:")
    for name, (sec, lo, hi, dflt) in PARAM_DEFS.items():
        print(f"    {name:>12s} [{lo:>7.3f}, {hi:>7.3f}]  default={dflt}")
    print("=" * 70)

    # Parameter bounds
    param_names = list(PARAM_DEFS.keys())
    bounds = [(PARAM_DEFS[p][1], PARAM_DEFS[p][2]) for p in param_names]

    # Run DE
    print(f"\n{'─'*70}")
    print(f"  Starting Flood-Focused DE...")
    print(f"  PopSize={popsize}, MaxIter={maxiter}, Workers={workers}")
    print(f"  Max evals = {popsize * (maxiter + 1)}")
    print(f"{'─'*70}\n")

    t_start = time.time()

    result = differential_evolution(
        single_eval,
        bounds,
        strategy='rand1bin',
        maxiter=maxiter,
        popsize=popsize,
        tol=0.001,
        mutation=(0.5, 1.5),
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

    # Best parameters
    best_params = {name: result.x[i] for i, name in enumerate(param_names)}
    print(f"\n  Best Parameters ({len(best_params)} total):")
    for name, val in best_params.items():
        lo, hi = PARAM_DEFS[name][1], PARAM_DEFS[name][2]
        dflt = PARAM_DEFS[name][3]
        at_bound = ""
        if abs(val - lo) < 0.001 * (hi - lo):
            at_bound = " <- HIT LOWER"
        elif abs(val - hi) < 0.001 * (hi - lo):
            at_bound = " -> HIT UPPER"
        print(f"    {name:>12s}: {val:8.4f}  [{lo:.3f}, {hi:.3f}]  default={dflt}{at_bound}")

    # Re-evaluate best with full diagnostics
    print(f"\n{'─'*70}")
    print(f"  Re-evaluating best parameters...")
    print(f"{'─'*70}")

    best_dir = os.path.join(OUTPUT_DIR, 'r', 'best')
    os.makedirs(best_dir, exist_ok=True)

    MAX_RETRIES = 3
    ok = False
    last_err = ""
    for attempt in range(1, MAX_RETRIES + 1):
        # Clean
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
        print(f"  Attempt {attempt}/{MAX_RETRIES} failed, retrying...")
        if err_text:
            print(f"  Stderr: ...{err_text.strip()[-200:]}")
        time.sleep(5)

    if ok:
        # Full diagnostics
        sim_df = extract_discharge(best_dir, CALIB_YEARS)
        kge, r_val, alpha_val, beta_val = np.nan, np.nan, np.nan, np.nan
        qsim, qobs = np.nan, np.nan
        beta_ams = np.nan
        timing_penalty = np.nan
        mean_offset = np.nan
        yearly_offsets = {}

        if not sim_df.empty:
            common = sim_df.index.intersection(OBSERVED.index)
            if len(common) >= 12:
                s = sim_df.loc[common, 'Discharge'].values
                o = OBSERVED.loc[common, 'Discharge'].values
                kge, r_val, alpha_val, beta_val = calc_kge(s, o)
                qsim, qobs = np.mean(s), np.mean(o)
                beta_ams, n_ams = calc_ams_bias(
                    sim_df.loc[common, 'Discharge'],
                    OBSERVED.loc[common, 'Discharge'])
                timing_penalty, mean_offset, n_timing, yearly_offsets = calc_peak_timing_penalty(
                    sim_df.loc[common, 'Discharge'],
                    OBSERVED.loc[common, 'Discharge'])

        obj = composite_objective(kge, beta_ams, timing_penalty)

        print(f"\n  Best Model Diagnostics:")
        print(f"    KGE       = {kge:.4f}")
        print(f"    r         = {r_val:.4f}")
        print(f"    alpha     = {alpha_val:.4f}")
        print(f"    beta      = {beta_val:.4f}")
        print(f"    Qsim      = {qsim:.1f} m3/s")
        print(f"    Qobs      = {qobs:.1f} m3/s")
        print(f"    AMS bias  = {beta_ams:.4f}" if not np.isnan(beta_ams) else "    AMS bias  = N/A")
        print(f"    Peak Month Offset = {mean_offset:.1f} months" if not np.isnan(mean_offset) else "    Peak Month Offset = N/A")
        for yr, yd in sorted(yearly_offsets.items()):
            print(f"      {yr}: sim_peak={yd['sim_peak_month']} obs_peak={yd['obs_peak_month']} offset={yd['offset']}mo")
        print(f"    CompositeObj = {obj:.4f}")

        # Seasonal KGE
        for season, months in [('DJF', [12,1,2]), ('MAM', [3,4,5]), ('JJA', [6,7,8]), ('SON', [9,10,11])]:
            common = sim_df.index.intersection(OBSERVED.index)
            sim_s = sim_df.loc[common]
            obs_s = OBSERVED.loc[common]
            mask_s = sim_s.index.month.isin(months)
            if mask_s.sum() >= 3:
                sk, _, _, _ = calc_kge(sim_s.loc[mask_s, 'Discharge'].values,
                                        obs_s.loc[mask_s, 'Discharge'].values)
                print(f"    KGE_{season}  = {sk:.4f}")

        # Save final result
        final_file = os.path.join(OUTPUT_DIR, 'r', 'best_flood.json')
        final_result = {
            'version': 'flood_focused_v2',
            'KGE': round(float(kge), 4) if not np.isnan(kge) else None,
            'r': round(float(r_val), 4) if not np.isnan(r_val) else None,
            'alpha': round(float(alpha_val), 4) if not np.isnan(alpha_val) else None,
            'beta': round(float(beta_val), 4) if not np.isnan(beta_val) else None,
            'Qs': round(float(qsim), 1) if not np.isnan(qsim) else None,
            'Qo': round(float(qobs), 1) if not np.isnan(qobs) else None,
            'beta_ams': round(float(beta_ams), 4) if not np.isnan(beta_ams) else None,
            'timing_offset_months': round(float(mean_offset), 1) if not np.isnan(mean_offset) else None,
            'composite_obj': round(float(obj), 4),
            'yearly_offsets': yearly_offsets,
            'params': {k: round(float(v), 4) for k, v in best_params.items()},
            'config': {
                'n_params': len(PARAM_DEFS),
                'calib_years': CALIB_YEARS,
                'peak_weight': PEAK_WEIGHT,
                'timing_weight': TIMING_WEIGHT,
                'sca_enabled': False,
                'temp_source': 'TPMFD',
                'prec_source': 'TPMFD',
                'tcorr': 0.0,
                'sw_radiation': True,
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
            print(f"  Last error: {last_err.strip()[-500:]}")

    print(f"\n{'='*70}")
    print(f"  Flood-Focused DE Complete!")
    print(f"  Total time: {elapsed/60:.1f} min")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"{'='*70}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description='SPHY Flood-Focused DE Calibration v2')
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
