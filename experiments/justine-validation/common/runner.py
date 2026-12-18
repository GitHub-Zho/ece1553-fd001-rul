"""Command line shared by the per-window scripts:  python windows/mlp_w10.py [tune|freeze|final|all]"""
import argparse

from . import train


def run_window(W):
    p = argparse.ArgumentParser(description=f"MLP with a {W}-cycle input window")
    p.add_argument("stage", nargs="?", default="all", choices=["tune", "freeze", "final", "all"])
    stage = p.parse_args().stage
    if stage in ("tune", "all"):
        train.tune(W)
    if stage in ("freeze", "all"):
        train.freeze(W)
    if stage in ("final", "all"):
        train.final(W)
