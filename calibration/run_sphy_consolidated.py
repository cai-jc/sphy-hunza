#!/usr/bin/env python
"""Lightweight wrapper for the SPHY integrated model, called by DE calibration scripts.

Usage:
    python run_sphy_consolidated.py <cfg_path> <eval_dir>

The model uses a relative import layout (modules/, utilities/, ET.py, etc.)
so this script adds the model directory to sys.path before importing sphy.
"""

import sys
import os
import configparser


def main() -> None:
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <cfg_path> <eval_dir>", file=sys.stderr)
        sys.exit(1)

    cfg_path = sys.argv[1]
    eval_dir = sys.argv[2]

    # Add the SPHY model directory to sys.path so relative imports work
    model_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "model")
    )
    sys.path.insert(0, model_dir)

    # Set PROJ_LIB to the conda environment's proj database
    proj_lib = os.path.join(sys.prefix, "Library", "share", "proj")
    if os.path.exists(proj_lib):
        os.environ["PROJ_LIB"] = proj_lib

    # Read the base configuration
    config = configparser.RawConfigParser()
    with open(cfg_path, "r", encoding="utf-8-sig") as f:
        config.read_file(f)

    # Override [DIRS] outputdir with eval_dir
    outdir = eval_dir.replace("\\", "/")
    if not outdir.endswith("/"):
        outdir += "/"
    config.set("DIRS", "outputdir", outdir)

    # Write a temporary config to eval_dir
    os.makedirs(eval_dir, exist_ok=True)
    temp_cfg = os.path.join(eval_dir, "sphy_config_temp.cfg")
    with open(temp_cfg, "w") as f:
        config.write(f)

    # Point sys.argv[1] at the temporary config, then import sphy.
    # The module-level code in sphy.py will read sys.argv[1], instantiate
    # the model, run it, and move output files to the configured outputdir.
    sys.argv = [sys.argv[0], temp_cfg]

    # Print model info before triggering run
    print("SPHY consolidated wrapper")
    print(f"  Model dir: {model_dir}")
    print(f"  Config:    {cfg_path}")
    print(f"  Output:    {eval_dir}")

    # Set CWD to eval_dir so TSS files are generated in an isolated directory.
    # This prevents race conditions when multiple SPHY instances run in parallel
    # (all would otherwise write TSS to the shared parent CWD and overwrite each other).
    os.chdir(eval_dir)

    # Trigger model execution via import — module-level code in sphy.py
    # reads sys.argv[1], instantiates the model, and runs it.
    from sphy import sphy  # noqa: F401


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"run_sphy_consolidated: ERROR: {e}", file=sys.stderr)
        sys.exit(1)
