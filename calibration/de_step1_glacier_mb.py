#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SPHY Step 1 DE Calibration — Glacier Melt Parameters via Geodetic Mass Balance
===============================================================================

Four-parameter DE calibration of glacier melt against Wu et al. (2023)
20-year glacier height change observations, following Lutz et al. (2016).

Parameters:  DDFG, DDFDG, SRFG, SRFDG, k_cold, f_refreeze  (6 params: DDF + SR + cold content)
Objective:   Minimize weighted RMSE + bias in simulated vs observed annual
             glacier mass balance (m w.e. yr⁻¹), aggregated to MODID grid.

Calibration: 2008 spinup → 2009-2012 eval (4 years)
Fixed params: TT=0, DDFS=5, SnowSC=0.25, SnowF=0.16, GlacF=0.5,
              alphaGw=0.004, deltaGw=10, K_eff=1.72, kx=0.85,
              k_cold=0.0, f_refreeze=0.0 (disabled for Step 1),
              Tcorr_fact=2.0

References:
  Lutz et al. (2016) — PLOS ONE, 11(11), e0165630
  Wu et al. (2023) — China Scientific Data, 8(4)
  Bolch et al. (2017) — The Cryosphere, 11, 531-539

Usage:
  python de_step1_glacier_mb.py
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
MB_TARGET    = r"D:\claude\projects\sphy\calibration\glacier_mb_target.csv"
OUTPUT_DIR   = r"D:\o\de_step1_glacier_mb"

# ── Calibration period (matching de_flood_v2) ──
SPINUP_YEARS = 1
START_YEAR   = 2008  # spinup
CALIB_YEARS  = [2009, 2010, 2011, 2012]  # 4-year eval

# ── Objective weights ──
W_BIAS = 0.4   # |mean(MB_sim - MB_obs)|
W_RMSE = 0.6   # RMSE(MB_sim, MB_obs) / std(MB_obs)

# ══════════════════════════════════════════════════════════════
# Parameter Definitions — 4 free (Step 1: glacier melt only)
# ══════════════════════════════════════════════════════════════

PARAM_DEFS = {
    # Clean-ice degree-day factor. Lutz 2016 range [5-8], Hock 2003 [3-15].
    "DDFG":       ("GLACIER",   1.0,  15.0,  4.0),
    # Debris-ice degree-day factor. Lutz 2016 range [2-4.5], best=3.0.
    "DDFDG":      ("GLACIER",   0.5,   6.0,  1.5),
    # Clean-ice shortwave radiation factor. SRFG * (1-alpha) * SW contribution.
    "SRFG":       ("GLACIER",   0.1,   3.0,  1.0),
    # Debris-ice shortwave radiation factor.
    "SRFDG":      ("GLACIER",   0.05,  2.0,  0.6),
    # Cold content factor (Hock 2005). Buffers spring melt onset.
    "k_cold":     ("GLACIER",   0.01,  0.50,  0.10),
    # Internal refreezing fraction (Hock 2005).
    "f_refreeze": ("GLACIER",   0.01,  0.50,  0.30),
}

# Fixed parameters (locked during Step 1)
FIXED_PARAMS = {
    # Snow
    "TCrit":      ("SNOW",         -2.5),
    "DDFS":       ("SNOW",          5.0),
    "SnowSC":     ("SNOW",          0.25),
    "SnowF":      ("SNOW",          0.16),
    # Glacier (non-melt)
    "TT":         ("GLACIER",       0.0),
    "GlacF":      ("GLACIER",       0.50),
    # Groundwater
    "alphaGw":    ("GROUNDW_PARS",  0.004),
    "deltaGw":    ("GROUNDW_PARS", 10.0),
    # Infiltration
    "K_eff":      ("INFILTRATION",  1.72),
    # Routing
    "kx":         ("ROUTING",       0.85),
    # Climate
    "Tcorr_fact": ("CLIMATE",       2.0),
}

# ══════════════════════════════════════════════════════════════
# Load observed MB target
# ══════════════════════════════════════════════════════════════

def load_mb_target():
    """Load preprocessed glacier MB target (per-MODID observed MB rate)."""
    df = pd.read_csv(MB_TARGET)
    df = df.set_index('MOD_ID')
    print(f"Loaded MB target: {len(df)} MODID cells")
    print(f"  MB_obs mean={df['MB_obs_mwe_yr'].mean():.4f}, "
          f"std={df['MB_obs_mwe_yr'].std():.4f} m w.e. yr-1")
    return df

MB_TARGET_DF = load_mb_target()
MB_OBS_STD = MB_TARGET_DF['MB_obs_mwe_yr'].std()

# ══════════════════════════════════════════════════════════════
# Utility Functions
# ══════════════════════════════════════════════════════════════

def load_simulated_mb(eval_dir, calib_years):
    """Read annual glacier MB CSV files written by glacier.py.

    Returns DataFrame indexed by MOD_ID with mean annual MB over calib years.
    """
    mb_frames = []
    for wy in calib_years:
        csv_path = os.path.join(eval_dir, f'glacier_mb_annual_{wy}.csv')
        if not os.path.exists(csv_path):
            print(f"  WARNING: Missing MB file for WY {wy}: {csv_path}")
            continue
        df = pd.read_csv(csv_path)
        df = df.set_index('MOD_ID')
        mb_frames.append(df['MB_mm'])

    if not mb_frames:
        return None

    # Mean over available years, convert mm → m w.e.
    mb_mean_mm = pd.concat(mb_frames, axis=1).mean(axis=1)
    mb_mean_mwe = mb_mean_mm / 1000.0
    return mb_mean_mwe


def calc_mb_objective(mb_sim, mb_obs):
    """Compute MB objective: w_bias × |bias| + w_rmse × RMSE/std(obs).

    Returns (objective_value, bias, rmse, n_cells, details_dict).
    """
    # Align sim and obs on MOD_ID
    common = mb_sim.index.intersection(mb_obs.index)
    if len(common) < 5:
        return 1e9, np.nan, np.nan, len(common), {}

    s = mb_sim.loc[common].values
    o = mb_obs.loc[common].values

    # Remove NaN
    mask = ~(np.isnan(s) | np.isnan(o))
    s, o = s[mask], o[mask]
    if len(s) < 5:
        return 1e9, np.nan, np.nan, len(s), {}

    bias = np.mean(s - o)
    rmse = np.sqrt(np.mean((s - o)**2))
    rmse_norm = rmse / MB_OBS_STD if MB_OBS_STD > 0 else rmse

    obj = W_BIAS * abs(bias) + W_RMSE * rmse_norm

    details = {
        'bias_mwe_yr': round(float(bias), 6),
        'rmse_mwe_yr': round(float(rmse), 6),
        'rmse_norm': round(float(rmse_norm), 4),
        'n_cells': len(s),
        'mean_sim': round(float(np.mean(s)), 6),
        'mean_obs': round(float(np.mean(o)), 6),
    }
    return obj, bias, rmse, len(s), details


# ══════════════════════════════════════════════════════════════
# Config & Model Runner
# ══════════════════════════════════════════════════════════════

def make_config(param_values, eval_dir):
    """Create SPHY config with Step 1 parameters + fixed defaults."""
    config = configparser.RawConfigParser()
    config.read(BASE_CONFIG, encoding='utf-8-sig')

    # ── Timing: 2008-2012 ──
    config.set('TIMING', 'startyear', str(START_YEAR))
    config.set('TIMING', 'startmonth', '1')
    config.set('TIMING', 'startday', '1')
    config.set('TIMING', 'endyear', str(CALIB_YEARS[-1]))
    config.set('TIMING', 'endmonth', '12')
    config.set('TIMING', 'endday', '31')
    config.set('TIMING', 'spinupyears', str(SPINUP_YEARS))

    # ── Output dir ──
    p = eval_dir.replace('\\', '/')
    if not p.endswith('/'):
        p += '/'
    if not config.has_section('DIRS'):
        config.add_section('DIRS')
    config.set('DIRS', 'outputdir', p)

    # ── Climate (TPMFD unified source) ──
    if not config.has_section('CLIMATE'):
        config.add_section('CLIMATE')
    config.set('CLIMATE', 'tcorr_monthly', '0,0,0,0,0,0,0,0,0,0,0,0')
    config.set('CLIMATE', 'tcorr_scale', '0.0')
    config.set('CLIMATE', 'pcorr_fact', 'pcorr_1.0.map')
    config.set('CLIMATE', 'precnetcdf',
               r'D:\sphy\sphy3.0\SPHY-3.0\inputs\force\prcp_daily_TPMFD_2000_2023_hunza.nc')
    config.set('CLIMATE', 'precnetcdfinput',
               'tp,longitude,latitude,linear,1,epsg:4326,epsg:32643')
    config.set('CLIMATE', 'sw', 'force/sw')
    config.set('CLIMATE', 'swnetcdfflag', '0')

    # ── Temperature: TPMFD 2000-2019 ──
    # Ensure temp points to TPMFD
    try:
        config.set('CLIMATE', 'tempnetcdf',
                   r'D:\sphy\sphy3.0\SPHY-3.0\inputs\force\tmean_daily_TPMFD_2000_2019_hunza.nc')
    except:
        pass

    # ── Reporting: disable heavy CSV ──
    if not config.has_section('REPORTING'):
        config.add_section('REPORTING')
    for flag in ['mm_rep_flag', 'qtot_mm_flag', 'qsnow_mm_flag', 'qrootr_mm_flag',
                 'qrootd_mm_flag', 'qrain_mm_flag', 'gmelt_mm_flag',
                 'qglac_mm_flag', 'qbase_mm_flag']:
        config.set('REPORTING', flag, '0')

    # ── SCA OFF ──
    if not config.has_section('SCA'):
        config.add_section('SCA')
    config.set('SCA', 'sca_flag', '0')

    # ── Disable per-glacier reporting (saves ~700MB/eval) ──
    if not config.has_section('GLACIER'):
        config.add_section('GLACIER')
    config.set('GLACIER', 'glacid_flag', '0')

    # ── Set STEP 1 parameters (glacier melt) ──
    for pname, val in param_values.items():
        section = PARAM_DEFS[pname][0]
        if not config.has_section(section):
            config.add_section(section)
        config.set(section, pname.lower(), str(val))

    # ── Set FIXED parameters ──
    for pname, (section, val) in FIXED_PARAMS.items():
        if not config.has_section(section):
            config.add_section(section)
        config.set(section, pname.lower(), str(val))

    # Write config to temp file
    os.makedirs(os.path.join(OUTPUT_DIR, 't'), exist_ok=True)
    fd, cfg_path = tempfile.mkstemp(
        dir=os.path.join(OUTPUT_DIR, 't'), prefix='s1_', suffix='.cfg')
    os.close(fd)
    with open(cfg_path, 'w', encoding='utf-8') as f:
        config.write(f)
    return cfg_path


def run_model(cfg_path, eval_dir):
    """Run SPHY model via subprocess. Returns True on success."""
    os.makedirs(eval_dir, exist_ok=True)
    cmd = [sys.executable, MODEL_SCRIPT, cfg_path, eval_dir]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True,
            cwd=os.path.dirname(MODEL_SCRIPT))
        if proc.returncode != 0:
            stderr_tail = proc.stderr.strip().split('\n')[-5:] if proc.stderr else []
            print(f"  Model FAILED (rc={proc.returncode}): {stderr_tail}")
            return False
        return True
    except Exception as e:
        print(f"  Model ERROR: {e}")
        return False


# ══════════════════════════════════════════════════════════════
# Objective Function (parallel-safe, follows de_flood_v2 pattern)
# ══════════════════════════════════════════════════════════════

_eval_counter = [0]  # mutable for module-level increment (approximate under parallelism)


def single_eval(x):
    """Evaluate one 4-param set. Returns MB objective (minimize)."""
    param_names = list(PARAM_DEFS.keys())
    param_dict = {name: x[i] for i, name in enumerate(param_names)}

    eval_id = uuid.uuid4().hex[:6]
    eval_dir = os.path.join(OUTPUT_DIR, 'e', eval_id)
    os.makedirs(eval_dir, exist_ok=True)

    t0 = time.time()
    try:
        cfg_path = make_config(param_dict, eval_dir)
        ok = run_model(cfg_path, eval_dir)

        try:
            os.remove(cfg_path)
        except:
            pass

        if not ok:
            try:
                shutil.rmtree(eval_dir)
            except:
                pass
            return 1e10

        # Load simulated MB and compute objective
        mb_sim = load_simulated_mb(eval_dir, CALIB_YEARS)
        if mb_sim is None or len(mb_sim) < 5:
            try:
                shutil.rmtree(eval_dir)
            except:
                pass
            return 1e10

        obj, bias, rmse, n_cells, details = calc_mb_objective(
            mb_sim, MB_TARGET_DF['MB_obs_mwe_yr'])

        elapsed = time.time() - t0

        # Log (approximate counter under parallelism)
        _eval_counter[0] += 1
        cnt = _eval_counter[0]
        print(f"  [{cnt:04d}] obj={obj:.6f}  "
              f"bias={bias:.6f}  rmse={rmse:.4f}  n={n_cells}  "
              f"t={elapsed:.0f}s  "
              f"DDFG={param_dict['DDFG']:.2f}  "
              f"DDFDG={param_dict['DDFDG']:.2f}  "
              f"SRFG={param_dict['SRFG']:.2f}  "
              f"SRFDG={param_dict['SRFDG']:.2f}")

        # Write per-eval result to disk (parallel-safe)
        record = {
            'eval_id': eval_id,
            'objective': round(float(obj), 6),
            **{p: round(v, 6) for p, v in param_dict.items()},
            **details,
        }
        rec_path = os.path.join(OUTPUT_DIR, 'r', f'{eval_id}.json')
        with open(rec_path, 'w') as f:
            json.dump(record, f)

        # Clean up eval directory (keep only JSON record, like de_flood_v2.py)
        try:
            shutil.rmtree(eval_dir)
        except:
            pass
        return obj

    except Exception as e:
        try:
            shutil.rmtree(eval_dir)
        except:
            pass
        print(f"  [{eval_id}] ERROR: {e}")
        return 1e10


def _aggregate_results():
    """Aggregate all per-eval JSON files into pa_step1.jsonl and find best."""
    r_dir = os.path.join(OUTPUT_DIR, 'r')
    records = []
    best_obj = float('inf')
    best_params = None

    for fname in sorted(os.listdir(r_dir)):
        if not fname.endswith('.json'):
            continue
        try:
            with open(os.path.join(r_dir, fname)) as f:
                rec = json.load(f)
            records.append(rec)
            if rec.get('objective', 1e9) < best_obj:
                best_obj = rec['objective']
                best_params = {p: rec[p] for p in PARAM_DEFS}
        except:
            pass

    # Write aggregated JSONL (sorted by objective)
    pa_path = os.path.join(OUTPUT_DIR, 'pa_step1.jsonl')
    with open(pa_path, 'w') as f:
        for r in sorted(records, key=lambda r: r.get('objective', 1e9)):
            f.write(json.dumps(r) + '\n')

    return records, best_obj, best_params


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════

def main(popsize=15, maxiter=10, workers=12, seed=42):
    run_start = datetime.now()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for sub in ['t', 'e', 'r']:
        d = os.path.join(OUTPUT_DIR, sub)
        os.makedirs(d, exist_ok=True)
        # Clean per-eval records from previous run (keep best/)
        if sub == 'r':
            for f in os.listdir(d):
                fp = os.path.join(d, f)
                if os.path.isfile(fp) and f != 'best':
                    os.remove(fp)

    print("=" * 70)
    print("  SPHY Step 1 DE — Glacier Melt via Geodetic MB")
    print(f"  Model:  consolidated 3.1.1 + Hock radiation (cold content OFF)")
    print(f"  Data:   TPMFD Temp + Precip, Wu et al. (2023) glacier Δh")
    print(f"  Years:  {CALIB_YEARS} ({len(CALIB_YEARS)}yr eval, {SPINUP_YEARS}yr spinup)")
    print(f"  Params: {len(PARAM_DEFS)} free — {list(PARAM_DEFS.keys())}")
    print(f"  MB target: {MB_TARGET} ({len(MB_TARGET_DF)} cells)")
    print(f"  DE:      strategy=rand1bin, popsize={popsize}, maxiter={maxiter}, workers={workers}")
    print(f"  Output:  {OUTPUT_DIR}")
    print(f"  Bounds:")
    for name, (sec, lo, hi, dflt) in PARAM_DEFS.items():
        print(f"    {name:>12s} [{lo:>7.3f}, {hi:>7.3f}]  default={dflt}")
    print("=" * 70)

    param_names = list(PARAM_DEFS.keys())
    bounds = [(PARAM_DEFS[p][1], PARAM_DEFS[p][2]) for p in param_names]

    print(f"\n{'─'*70}")
    print(f"  Starting Step 1 DE...")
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

    # Best parameters from DE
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

    # ── Re-evaluate best with full diagnostics ──
    print(f"\n{'─'*70}")
    print(f"  Re-evaluating best parameters...")
    print(f"{'─'*70}")

    best_dir = os.path.join(OUTPUT_DIR, 'r', 'best')
    os.makedirs(best_dir, exist_ok=True)

    MAX_RETRIES = 3
    ok = False
    last_err = ""
    for attempt in range(1, MAX_RETRIES + 1):
        if attempt > 1:
            print(f"  Retry {attempt}/{MAX_RETRIES}...")
        eval_dir = os.path.join(OUTPUT_DIR, 'e', 'best')
        if os.path.exists(eval_dir):
            shutil.rmtree(eval_dir)
        os.makedirs(eval_dir, exist_ok=True)

        cfg_path = make_config(best_params, eval_dir)
        ok = run_model(cfg_path, eval_dir)
        try:
            os.remove(cfg_path)
        except:
            pass

        if ok:
            mb_sim = load_simulated_mb(eval_dir, CALIB_YEARS)
            if mb_sim is not None and len(mb_sim) >= 5:
                break
            else:
                ok = False
                last_err = "no MB data"
        else:
            last_err = "model failed"

    if ok:
        obj, bias, rmse, n_cells, details = calc_mb_objective(
            mb_sim, MB_TARGET_DF['MB_obs_mwe_yr'])
        print(f"  Best re-eval: obj={obj:.6f}  bias={bias:.6f}  rmse={rmse:.4f}  n={n_cells}")
        print(f"    mean_sim={details['mean_sim']:.6f}  mean_obs={details['mean_obs']:.6f}")

        # Write diagnostic comparison CSV
        mb_sim.name = 'MB_sim_mwe_yr'
        comparison = pd.concat([mb_sim, MB_TARGET_DF['MB_obs_mwe_yr']], axis=1)
        comparison['MB_diff'] = comparison['MB_sim_mwe_yr'] - comparison['MB_obs_mwe_yr']
        comparison.to_csv(os.path.join(best_dir, 'mb_comparison.csv'), float_format='%.6f')
        print(f"  Saved: {os.path.join(best_dir, 'mb_comparison.csv')}")
    else:
        print(f"  WARNING: Best re-eval failed: {last_err}. Using DE-reported objective.")
        obj = result.fun
        bias, rmse, n_cells = np.nan, np.nan, 0

    # ── Save results ──
    # Aggregate all per-eval records
    records, agg_best_obj, agg_best_params = _aggregate_results()
    n_records = len(records)
    print(f"\n  Aggregated {n_records} evaluation records → pa_step1.jsonl")

    # step1_best.json
    best_out = {
        'params': {p: round(float(v), 4) for p, v in best_params.items()},
        'objective': round(float(obj), 6),
        'bias': round(float(bias), 6) if not np.isnan(bias) else None,
        'rmse': round(float(rmse), 6) if not np.isnan(rmse) else None,
        'n_cells': n_cells,
        'de_objective': round(float(result.fun), 6),
        'de_nfev': result.nfev,
        'de_success': result.success,
        'de_message': result.message,
    }
    best_path = os.path.join(OUTPUT_DIR, 'step1_best.json')
    with open(best_path, 'w') as f:
        json.dump(best_out, f, indent=2)
    print(f"  Saved: {best_path}")

    # step1_bounds.json (Step 2 soft-lock: ±30%)
    bounds_soft = {}
    for p, v in best_params.items():
        lo = max(PARAM_DEFS[p][1], v * 0.7)
        hi = min(PARAM_DEFS[p][2], v * 1.3)
        bounds_soft[p] = {
            'best': round(float(v), 4),
            'lower': round(float(lo), 4),
            'upper': round(float(hi), 4),
        }
    bounds_path = os.path.join(OUTPUT_DIR, 'step1_bounds.json')
    with open(bounds_path, 'w') as f:
        json.dump({
            **bounds_soft,
            'source': 'step1_glacier_mb',
            'objective_value': round(float(obj), 6),
            'n_evals': n_records,
        }, f, indent=2)
    print(f"  Saved: {bounds_path}")

    elapsed_total = (datetime.now() - run_start).total_seconds()
    print(f"\n{'='*70}")
    print(f"  Step 1 Complete.  Total time: {elapsed_total/60:.1f} min")
    print(f"  Ready for Step 2 (SCA calibration).")
    print(f"{'='*70}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='SPHY Step 1 DE: Glacier Melt via Geodetic MB')
    parser.add_argument('--popsize', type=int, default=15,
                        help='DE population size (default: 15, for 6 params)')
    parser.add_argument('--maxiter', type=int, default=10,
                        help='DE max iterations (default: 10)')
    parser.add_argument('--workers', type=int, default=12,
                        help='Parallel workers (default: 12)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    args = parser.parse_args()
    main(popsize=args.popsize, maxiter=args.maxiter,
         workers=args.workers, seed=args.seed)
