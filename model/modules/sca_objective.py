# SCA (Snow Cover Area) Dual-Objective Module for SPHY
# =====================================================
# Tracks daily snow cover by elevation band during model run
# and computes SCA error vs MODIS climatology for KGE+SCA
# dual-objective calibration.
#
# Integration:
#   In model __init__:   sca_objective.init(self, pcr, config)
#   In model dynamic():  sca_objective.daily(self, pcr)
#   After model run:     sca_objective.finalize(self, output_dir) -> dict
#
# Standalone use (post-run, no model modification needed):
#   from modules.sca_objective import SCAPostProcessor
#   proc = SCAPostProcessor(dem_path, clone_path)
#   proc.process_daily_maps(snow_map_dir)  # reads SnowS_*.map files
#   rmse = proc.compute_sca_rmse()
#   obj = proc.combined_objective(kge)

import numpy as np
import os
import sys
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')

# ============================================================
# MODIS SCA Monthly Climatology (2000-2009, NIEER_CGF-MODIS_SCE_V02)
# Aggregated to SPHY 5km grid, 5 elevation bands
# Source: D:/claude/results/sca_validation/modis_sca_climatology.csv
# ============================================================

MODIS_SCA_CLIM = {
    '1500-2500m (valley)':             [17.1, 14.2,  8.9,  4.8,  1.1,  0.3,  0.0,  0.0,  0.2,  0.7,  2.3,  8.8],
    '2500-3500m (lower montane)':      [55.4, 55.2, 43.1, 32.4, 13.5,  5.0,  1.1,  0.7,  3.0,  6.6, 15.3, 38.9],
    '3500-4500m (snow transition)':    [83.8, 86.8, 85.0, 81.0, 61.0, 40.2, 16.7, 10.0, 26.5, 46.6, 58.4, 75.9],
    '4500-5500m (glacier zone)':       [96.5, 97.9, 97.8, 97.1, 93.4, 84.1, 67.2, 60.6, 76.0, 88.3, 90.4, 94.0],
    '5500-6500m (high accumulation)':  [94.7, 97.5, 97.4, 95.4, 96.0, 95.5, 93.1, 91.4, 96.2, 94.4, 92.1, 91.6],
}

# Default elevation bands (meters above sea level)
DEFAULT_BANDS = [
    (1500, 2500, '1500-2500m (valley)'),
    (2500, 3500, '2500-3500m (lower montane)'),
    (3500, 4500, '3500-4500m (snow transition)'),
    (4500, 5500, '4500-5500m (glacier zone)'),
    (5500, 6500, '5500-6500m (high accumulation)'),
]

# Default calibration bands: B3 (snow transition) + B4 (glacier zone)
# Excludes valley (artifact) and high accumulation (permanent snow)
DEFAULT_CALIB_BANDS = [2, 3]


# ============================================================
# In-Model Integration Functions
# ============================================================

def init(self, pcr, config):
    """Initialize SCA tracking in SPHY model.

    Reads DEM, builds elevation band masks, loads MODIS reference.
    Must be called from model __init__ after DEM is loaded.

    Config section [SCA]:
        sca_flag = 1              ; enable SCA tracking
        sca_threshold = 10.0      ; SWE threshold (mm) for binary snow cover
        sca_weight = 0.3          ; weight in dual objective
        sca_bands = 2,3           ; calibration band indices (0-based)
        sca_start_year =          ; override eval start year (default: startyear+spinup)
    """
    # ---- SCA parameters ----
    self.sca_threshold = config.getfloat('SCA', 'sca_threshold')
    self.sca_weight = config.getfloat('SCA', 'sca_weight')

    # Calibration bands
    try:
        bands_str = config.get('SCA', 'sca_bands')
        self.sca_calib_bands = [int(x.strip()) for x in bands_str.split(',')]
    except Exception:
        self.sca_calib_bands = DEFAULT_CALIB_BANDS

    # Override eval start year
    try:
        self.sca_eval_start = config.getint('SCA', 'sca_start_year')
    except Exception:
        self.sca_eval_start = None

    # ---- Build elevation band masks from DEM ----
    dem_np = pcr.pcr2numpy(self.DEM, self.MV)

    # Active cells (clone mask)
    clone_np = pcr.pcr2numpy(pcr.defined(self.DEM), self.MV)
    valid = (clone_np != self.MV) & (dem_np != self.MV) & (dem_np > 0)

    self.sca_band_masks = []
    self.sca_band_names = []
    self.sca_n_bands = len(DEFAULT_BANDS)

    for lo, hi, name in DEFAULT_BANDS:
        mask = valid & (dem_np >= lo) & (dem_np < hi)
        self.sca_band_masks.append(mask)
        self.sca_band_names.append(name)

    # Count cells per band for info
    band_counts = [int(m.sum()) for m in self.sca_band_masks]

    # ---- MODIS reference ----
    self.sca_modis_clim = np.array([MODIS_SCA_CLIM[name] for name in self.sca_band_names])

    # ---- Daily accumulator ----
    self.sca_daily_records = []  # each: [year, month, day, doy, [sca_b0, ...]]

    print(f"  SCA Module: {self.sca_n_bands} bands, threshold={self.sca_threshold}mm, "
          f"calib_bands={self.sca_calib_bands}, weight={self.sca_weight}")
    print(f"    Band cells: " +
          ", ".join(f"{n}={c}" for n, c in zip(self.sca_band_names, band_counts)))


def daily(self, pcr):
    """Record daily SCA by elevation band.

    Called from model dynamic() each timestep after snow computation.
    Uses TotalSnowStore (mm SWE) with threshold to determine binary snow cover.
    """
    # Convert TotalSnowStore to numpy
    total_snow_np = pcr.pcr2numpy(self.TotalSnowStore, self.MV)

    # Binary snow cover with threshold (>10mm per Phase 0 calibration)
    snow_cover = total_snow_np > self.sca_threshold

    # Compute SCA fraction (%) per band
    sca_vals = []
    for mask in self.sca_band_masks:
        if mask.sum() > 0:
            sca_vals.append(float(snow_cover[mask].mean() * 100.0))
        else:
            sca_vals.append(np.nan)

    # Record
    self.sca_daily_records.append({
        'year': self.curdate.year,
        'month': self.curdate.month,
        'day': self.curdate.day,
        'doy': self.curdate.timetuple().tm_yday,
        'sca': sca_vals,
    })


def compute_monthly_clim(self, start_year=None, end_year=None):
    """Compute SPHY monthly SCA climatology from accumulated daily records.

    Args:
        start_year: Filter records starting from this year
        end_year: Filter records ending at this year

    Returns:
        monthly_clim: (n_bands, 12) array of monthly mean SCA (%)
        monthly_count: (n_bands, 12) array of days per month
    """
    records = self.sca_daily_records
    if start_year:
        records = [r for r in records if r['year'] >= start_year]
    if end_year:
        records = [r for r in records if r['year'] <= end_year]

    monthly_sum = np.zeros((self.sca_n_bands, 12))
    monthly_count = np.zeros((self.sca_n_bands, 12))

    for rec in records:
        m = rec['month'] - 1
        for bi, sca_val in enumerate(rec['sca']):
            if not np.isnan(sca_val):
                monthly_sum[bi, m] += sca_val
                monthly_count[bi, m] += 1

    monthly_clim = np.full((self.sca_n_bands, 12), np.nan)
    mask = monthly_count > 0
    monthly_clim[mask] = monthly_sum[mask] / monthly_count[mask]

    return monthly_clim, monthly_count


def compute_sca_rmse(self, start_year=None, end_year=None):
    """Compute SCA RMSE vs MODIS climatology for calibration bands.

    Returns:
        rmse: Root mean square error (% SCA)
        bias: Mean bias (% SCA, SPHY - MODIS)
        monthly_clim: SPHY monthly climatology (n_bands, 12)
    """
    sphy_clim, counts = self.sca_objective.compute_monthly_clim(self, start_year, end_year)

    errors = []
    for bi in self.sca_calib_bands:
        for m in range(12):
            sphy_val = sphy_clim[bi, m]
            modis_val = self.sca_modis_clim[bi, m]
            if not np.isnan(sphy_val):
                errors.append(sphy_val - modis_val)

    if not errors:
        return np.nan, np.nan, sphy_clim

    errors_arr = np.array(errors)
    rmse = np.sqrt(np.mean(errors_arr ** 2))
    bias = np.mean(errors_arr)
    return rmse, bias, sphy_clim


def combined_objective(kge, sca_rmse, sca_weight=None):
    """Compute combined KGE+SCA dual objective.

    Obj = (1 - KGE) + w_sca * (SCA_RMSE / 100)

    Lower is better (for DE minimization).
    Typical range: KGE in [0, 1], SCA_RMSE in [10, 50]% → (1-KGE) in [0, 1], SCA_RMSE/100 in [0.1, 0.5]

    Args:
        kge: Kling-Gupta Efficiency
        sca_rmse: SCA RMSE (%)
        sca_weight: Weight for SCA term (default: 0.3)
    """
    if sca_weight is None:
        sca_weight = 0.3
    return (1.0 - kge) + sca_weight * (sca_rmse / 100.0)


def finalize(self, output_dir=None):
    """Compute final SCA metrics and write diagnostics.

    Called after model run completes. Writes SCA comparison CSV and summary.

    Returns:
        dict with keys: sca_rmse, sca_bias, sphy_monthly_clim, n_days, combined_obj
    """
    if not self.sca_daily_records:
        print("  SCA: WARNING - No records accumulated!")
        return {'sca_rmse': np.nan, 'sca_bias': np.nan, 'error': 'No SCA records'}

    # Determine evaluation period (exclude spinup)
    spinup_years = getattr(self, 'spinUpYears', 1)
    eval_start = self.sca_eval_start or (self.startYear + spinup_years)
    eval_end = self.endYear

    rmse, bias, sphy_clim = self.sca_objective.compute_sca_rmse(self, eval_start, eval_end)

    # Compute per-band monthly errors for diagnostics
    band_monthly_err = np.full((self.sca_n_bands, 12), np.nan)
    for bi in range(self.sca_n_bands):
        for m in range(12):
            if not np.isnan(sphy_clim[bi, m]):
                band_monthly_err[bi, m] = sphy_clim[bi, m] - self.sca_modis_clim[bi, m]

    result = {
        'sca_rmse': rmse,
        'sca_bias': bias,
        'n_days': len(self.sca_daily_records),
        'n_eval_days': len([r for r in self.sca_daily_records if r['year'] >= eval_start]),
        'eval_period': f'{eval_start}-{eval_end}',
        'sphy_monthly_clim': sphy_clim,
        'modis_monthly_clim': self.sca_modis_clim,
        'band_monthly_err': band_monthly_err,
        'band_names': self.sca_band_names,
        'calib_bands': self.sca_calib_bands,
        'sca_weight': self.sca_weight,
        'sca_threshold': self.sca_threshold,
    }

    # Print summary
    print(f"  SCA Results: RMSE={rmse:.2f}%, Bias={bias:+.2f}%, "
          f"days={result['n_eval_days']}, period={result['eval_period']}")

    # Write diagnostics
    if output_dir and not np.isnan(rmse):
        _write_diagnostics(result, output_dir)
        # Also write daily SCA CSV for standalone post-processing
        _write_daily_csv(self, output_dir)

    return result


def _write_diagnostics(result, output_dir):
    """Write SCA comparison CSV and summary text file."""
    import csv as _csv

    # ---- sca_comparison.csv ----
    csv_path = os.path.join(output_dir, 'sca_comparison.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = _csv.writer(f)
        header = ['band'] + [f'{m:02d}' for m in range(1, 13)]
        writer.writerow(header)

        for bi in range(len(result['band_names'])):
            # SPHY row
            sphy_row = [f"{result['band_names'][bi]}_SPHY"]
            for m in range(12):
                v = result['sphy_monthly_clim'][bi, m]
                sphy_row.append(f"{v:.1f}" if not np.isnan(v) else "N/A")
            writer.writerow(sphy_row)

            # MODIS row
            modis_row = [f"{result['band_names'][bi]}_MODIS"]
            for m in range(12):
                v = result['modis_monthly_clim'][bi, m]
                modis_row.append(f"{v:.1f}")
            writer.writerow(modis_row)

            # Delta row
            delta_row = [f"{result['band_names'][bi]}_DELTA"]
            for m in range(12):
                v = result['band_monthly_err'][bi, m]
                delta_row.append(f"{v:+.1f}" if not np.isnan(v) else "N/A")
            writer.writerow(delta_row)

    # ---- sca_summary.txt ----
    txt_path = os.path.join(output_dir, 'sca_summary.txt')
    with open(txt_path, 'w') as f:
        f.write("SCA Dual-Objective Validation Summary\n")
        f.write("=====================================\n")
        f.write(f"Eval period:     {result['eval_period']}\n")
        f.write(f"Days evaluated:  {result['n_eval_days']}\n")
        f.write(f"SCA threshold:   {result['sca_threshold']} mm\n")
        f.write(f"SCA weight:      {result['sca_weight']}\n")
        f.write(f"Calib bands:     {[result['band_names'][b] for b in result['calib_bands']]}\n")
        f.write(f"SCA RMSE:        {result['sca_rmse']:.2f}%\n")
        f.write(f"SCA Bias:        {result['sca_bias']:+.2f}%\n")
        f.write(f"\nMonthly SCA Delta (SPHY - MODIS, %):\n")
        header = f"{'Band':<30} " + " ".join([f"{m:>6}" for m in ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']])
        f.write(header + "\n")
        f.write("-" * len(header) + "\n")
        for bi in range(len(result['band_names'])):
            f.write(f"{result['band_names'][bi]:<30} ")
            for m in range(12):
                err = result['band_monthly_err'][bi, m]
                f.write(f"{err:+6.1f} " if not np.isnan(err) else "   N/A ")
            f.write("\n")

        # Highlight calibration band errors
        f.write(f"\nCalibration Band RMSE breakdown (%):\n")
        for bi in result['calib_bands']:
            errs = result['band_monthly_err'][bi]
            band_rmse = np.sqrt(np.nanmean(errs ** 2))
            f.write(f"  {result['band_names'][bi]}: RMSE={band_rmse:.1f}%\n")


def _write_daily_csv(self, output_dir):
    """Write daily SCA time series as CSV."""
    import csv as _csv

    path = os.path.join(output_dir, 'sca_daily.csv')
    with open(path, 'w', newline='') as f:
        writer = _csv.writer(f)
        header = ['year', 'month', 'day', 'doy'] + [name.replace(' ', '_').replace('(', '').replace(')', '') for name in self.sca_band_names]
        writer.writerow(header)
        for rec in self.sca_daily_records:
            row = [rec['year'], rec['month'], rec['day'], rec['doy']]
            for bi in range(self.sca_n_bands):
                v = rec['sca'][bi]
                row.append(f"{v:.3f}" if not np.isnan(v) else "")
            writer.writerow(row)
    print(f"    Wrote daily SCA: {path}")


# ============================================================
# Standalone Post-Run SCA Processor
# ============================================================

class SCAPostProcessor:
    """Post-run SCA processor for calibration scripts.

    Processes daily SPHY SnowS_*.map output files or sca_daily.csv
    to compute SCA metrics vs MODIS climatology.

    Usage:
        proc = SCAPostProcessor(dem_map_path, mask_path, threshold=10.0)
        # From sca_daily.csv (fast, requires SCA_FLAG=1 during model run):
        rmse = proc.from_csv(output_dir + '/sca_daily.csv')
        # From SnowS_*.map files (slower, works without SCA module):
        rmse = proc.from_maps(output_dir, start_year=2001, end_year=2002)
        obj = proc.combined_objective(kge)
    """

    def __init__(self, dem_map_path=None, mask_path=None,
                 threshold=10.0, calib_bands=None, sca_weight=0.3):
        """Initialize SCA post-processor.

        Args:
            dem_map_path: Path to DEM PCRaster map (.map)
            mask_path: Path to clone mask PCRaster map
            threshold: SWE threshold for binary snow cover (mm)
            calib_bands: List of band indices for RMSE calculation (default: [2,3])
            sca_weight: Weight in combined objective
        """
        self.threshold = threshold
        self.sca_weight = sca_weight
        self.calib_bands = calib_bands or DEFAULT_CALIB_BANDS
        self.band_names = [b[2] for b in DEFAULT_BANDS]
        self.n_bands = len(DEFAULT_BANDS)
        self.modis_clim = np.array([MODIS_SCA_CLIM[name] for name in self.band_names])

        # Build band masks from DEM if paths provided
        self.band_masks = None
        if dem_map_path and mask_path:
            self.band_masks = self._build_masks(dem_map_path, mask_path)

    def _build_masks(self, dem_path, mask_path):
        """Build elevation band masks from PCRaster DEM."""
        import subprocess, tempfile, shutil

        dem = _read_pcraster_map(dem_path)
        mask = _read_pcraster_map(mask_path)

        valid = (mask == 1) & (dem > 0) & (~np.isnan(dem))
        masks = []
        for lo, hi, _ in DEFAULT_BANDS:
            masks.append(valid & (dem >= lo) & (dem < hi))

        for i, (lo, hi, name) in enumerate(DEFAULT_BANDS):
            print(f"  Band {i}: {name} — {masks[i].sum()} cells")
        return masks

    def from_csv(self, csv_path, start_year=None, end_year=None):
        """Compute SCA RMSE from sca_daily.csv.

        The CSV must have columns: year, month, day, doy, band_0, band_1, ...
        This is written automatically when SCA_FLAG=1 in model config.
        """
        import pandas as pd

        df = pd.read_csv(csv_path)
        if start_year:
            df = df[df['year'] >= start_year]
        if end_year:
            df = df[df['year'] <= end_year]

        # Get band columns (skip year, month, day, doy)
        band_cols = [c for c in df.columns if c not in ['year', 'month', 'day', 'doy']]
        n_bands = min(len(band_cols), self.n_bands)

        # Compute monthly SCA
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

        errors = []
        for bi in self.calib_bands:
            if bi >= n_bands:
                continue
            for m in range(12):
                if not np.isnan(monthly_clim[bi, m]):
                    errors.append(monthly_clim[bi, m] - self.modis_clim[bi, m])

        if not errors:
            return np.nan, np.nan, monthly_clim

        errors_arr = np.array(errors)
        rmse = np.sqrt(np.mean(errors_arr ** 2))
        bias = np.mean(errors_arr)
        return rmse, bias, monthly_clim

    def from_maps(self, output_dir, pattern='SnowS_*.map',
                  start_year=None, end_year=None):
        """Compute SCA RMSE from daily SnowS PCRaster maps.

        Processes each daily snow storage map and aggregates by elevation band.
        Slower than from_csv() but works without SCA module integration.
        """
        import re, glob as _glob

        if self.band_masks is None:
            raise ValueError("DEM and mask paths required to process maps. "
                             "Provide dem_map_path and mask_path to constructor.")

        maps = sorted(_glob.glob(os.path.join(output_dir, pattern)))
        dated_maps = []
        for f in maps:
            match = re.match(r'.*SnowS_(\d{4})(\d{2})(\d{2})\.map', os.path.basename(f))
            if match:
                y, m, d = int(match.group(1)), int(match.group(2)), int(match.group(3))
                if (start_year is None or y >= start_year) and \
                   (end_year is None or y <= end_year):
                    dated_maps.append((datetime(y, m, d), f))

        print(f"  Processing {len(dated_maps)} SnowS maps...")

        monthly_sum = np.zeros((self.n_bands, 12))
        monthly_count = np.zeros((self.n_bands, 12))

        for idx, (dt, map_path) in enumerate(dated_maps):
            snow = _read_pcraster_map(map_path)
            snow_cover = snow > self.threshold
            for bi, mask in enumerate(self.band_masks):
                if mask.sum() > 0:
                    sca = snow_cover[mask].mean() * 100.0
                    monthly_sum[bi, dt.month - 1] += sca
                    monthly_count[bi, dt.month - 1] += 1
            if (idx + 1) % 100 == 0:
                print(f"    {idx+1}/{len(dated_maps)} — {dt.date()}")

        monthly_clim = np.full((self.n_bands, 12), np.nan)
        mask = monthly_count > 0
        monthly_clim[mask] = monthly_sum[mask] / monthly_count[mask]

        errors = []
        for bi in self.calib_bands:
            for m in range(12):
                if not np.isnan(monthly_clim[bi, m]):
                    errors.append(monthly_clim[bi, m] - self.modis_clim[bi, m])

        if not errors:
            return np.nan, np.nan, monthly_clim

        errors_arr = np.array(errors)
        rmse = np.sqrt(np.mean(errors_arr ** 2))
        bias = np.mean(errors_arr)
        return rmse, bias, monthly_clim

    def combined_objective(self, kge, sca_rmse):
        """KGE + SCA dual objective (lower is better)."""
        return (1.0 - kge) + self.sca_weight * (sca_rmse / 100.0)


def _read_pcraster_map(filepath):
    """Read PCRaster .map via gdal_translate → numpy."""
    import subprocess as _sp
    import tempfile as _tmp
    import shutil as _sh

    tmpdir = _tmp.mkdtemp()
    tif_path = os.path.join(tmpdir, 'temp.tif')
    try:
        _sp.run(['gdal_translate', '-of', 'GTiff', '-ot', 'Float32',
                 str(filepath), tif_path],
                capture_output=True, check=True)
        import rasterio
        with rasterio.open(tif_path) as ds:
            return ds.read(1)
    finally:
        _sh.rmtree(tmpdir, ignore_errors=True)


# ============================================================
# Quick-compute function for calibration scripts
# ============================================================

def compute_sca_objective_from_output(output_dir, kge, dem_path=None, mask_path=None,
                                       threshold=10.0, sca_weight=0.3, calib_bands=None):
    """One-shot function: compute dual objective from model output directory.

    Tries sca_daily.csv first (fast), falls back to SnowS maps (slow).

    Args:
        output_dir: Model output directory
        kge: KGE value (already computed from QAllDTS.tss)
        dem_path, mask_path: Required for fallback SnowS map processing
        threshold: SWE threshold for snow cover (mm)
        sca_weight: Weight in combined objective
        calib_bands: Band indices for RMSE

    Returns:
        dict with obj, sca_rmse, sca_bias, kge
    """
    proc = SCAPostProcessor(dem_path, mask_path, threshold, calib_bands, sca_weight)
    sca_rmse = np.nan

    # Try CSV first
    csv_path = os.path.join(output_dir, 'sca_daily.csv')
    if os.path.exists(csv_path):
        sca_rmse, sca_bias, _ = proc.from_csv(csv_path)
    # Fall back to maps
    elif dem_path and mask_path:
        sca_rmse, sca_bias, _ = proc.from_maps(output_dir)
    else:
        print("  WARNING: No sca_daily.csv and no DEM/mask paths — cannot compute SCA")
        return {'obj': np.nan, 'sca_rmse': np.nan, 'sca_bias': np.nan, 'kge': kge}

    obj = proc.combined_objective(kge, sca_rmse) if not np.isnan(sca_rmse) else np.nan
    return {'obj': obj, 'sca_rmse': sca_rmse, 'sca_bias': sca_bias, 'kge': kge}
