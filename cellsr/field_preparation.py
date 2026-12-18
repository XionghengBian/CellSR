"""
Numerical differentiation on periodic Cartesian grid fields for CellSR task discovery.

Converts raw velocity/pressure snapshots into a feature-rich DataFrame containing
first-order spatial derivatives, Laplacians, convective terms, and — when two
consecutive snapshots are provided — temporal derivatives du/dt, dv/dt, dw/dt.

Usage::

    snap0 = FieldSnapshot(u=..., v=..., w=..., p=..., dx=DX, dy=DX, dz=DX, t=0.0)
    snap1 = FieldSnapshot(u=..., v=..., w=..., p=..., dx=DX, dy=DX, dz=DX, t=0.002)
    df = FieldPreparer().prepare_pair(snap0, snap1)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class FieldSnapshot:
    """One time snapshot on a periodic Cartesian grid.

    Arrays must have shape (nz, ny, nx).  For a 2-D slice use nz=1.
    Grid spacings dx/dy/dz are in physical units (e.g. 2π/1024).
    """
    u: np.ndarray
    v: np.ndarray
    w: np.ndarray
    p: np.ndarray
    dx: float
    dy: float
    dz: float
    t: float
    window_id: int = 0

    @property
    def is_3d(self) -> bool:
        return self.u.shape[0] > 1

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.u.shape   # (nz, ny, nx)


# ---------------------------------------------------------------------------
# Finite-difference kernels (periodic BC via np.roll)
# ---------------------------------------------------------------------------

def _grad_4th(arr: np.ndarray, h: float, axis: int) -> np.ndarray:
    """4th-order central difference first derivative along `axis`."""
    return (
        -np.roll(arr, -2, axis=axis)
        + 8.0 * np.roll(arr, -1, axis=axis)
        - 8.0 * np.roll(arr,  1, axis=axis)
        + np.roll(arr,  2, axis=axis)
    ) / (12.0 * h)


def _grad2_4th(arr: np.ndarray, h: float, axis: int) -> np.ndarray:
    """4th-order central difference second derivative along `axis`."""
    return (
        -np.roll(arr, -2, axis=axis)
        + 16.0 * np.roll(arr, -1, axis=axis)
        - 30.0 * arr
        + 16.0 * np.roll(arr,  1, axis=axis)
        - np.roll(arr,  2, axis=axis)
    ) / (12.0 * h ** 2)


# ---------------------------------------------------------------------------
# Preparer
# ---------------------------------------------------------------------------

class FieldPreparer:
    """Computes derivative features from one or two FieldSnapshots.

    prepare_pair  — includes temporal derivatives (dudt, dvdt, dwdt, dpdt).
    prepare_single — spatial features only.
    """

    def prepare_pair(self, snap0: FieldSnapshot, snap1: FieldSnapshot, spatial_time: str = "start") -> pd.DataFrame:
        dt = snap1.t - snap0.t
        if abs(dt) < 1e-14:
            raise ValueError("snap0 and snap1 share the same time value; dt ≈ 0.")
        if spatial_time == "midpoint":
            midpoint = FieldSnapshot(**{name: (getattr(snap0, name) + getattr(snap1, name)) / 2
                for name in ("u", "v", "w", "p")}, dx=snap0.dx, dy=snap0.dy,
                dz=snap0.dz, t=(snap0.t + snap1.t) / 2, window_id=snap0.window_id)
            df = self._spatial_features(midpoint)
        elif spatial_time == "start":
            df = self._spatial_features(snap0)
        else:
            raise ValueError("spatial_time must be start or midpoint")
        # Forward finite difference for time derivatives (use snap0 spatial coords)
        df["dudt"] = ((snap1.u - snap0.u) / dt).ravel()
        df["dvdt"] = ((snap1.v - snap0.v) / dt).ravel()
        df["dwdt"] = ((snap1.w - snap0.w) / dt).ravel()
        df["dpdt"] = ((snap1.p - snap0.p) / dt).ravel()
        return df

    def prepare_single(self, snap: FieldSnapshot) -> pd.DataFrame:
        return self._spatial_features(snap)

    # ------------------------------------------------------------------

    def _spatial_features(self, snap: FieldSnapshot) -> pd.DataFrame:
        u, v, w, p = snap.u, snap.v, snap.w, snap.p
        dx, dy, dz = snap.dx, snap.dy, snap.dz
        is3d = snap.is_3d

        # --- first-order spatial derivatives ---
        dudx = _grad_4th(u, dx, axis=2)
        dudy = _grad_4th(u, dy, axis=1)
        dvdx = _grad_4th(v, dx, axis=2)
        dvdy = _grad_4th(v, dy, axis=1)
        dwdx = _grad_4th(w, dx, axis=2)
        dwdy = _grad_4th(w, dy, axis=1)
        dpdx = _grad_4th(p, dx, axis=2)
        dpdy = _grad_4th(p, dy, axis=1)

        if is3d:
            dudz = _grad_4th(u, dz, axis=0)
            dvdz = _grad_4th(v, dz, axis=0)
            dwdz = _grad_4th(w, dz, axis=0)
            dpdz = _grad_4th(p, dz, axis=0)
        else:
            dudz = dvdz = dwdz = dpdz = np.zeros_like(u)

        # --- Laplacians (viscous diffusion term: ν∇²u) ---
        lap_u = _grad2_4th(u, dx, 2) + _grad2_4th(u, dy, 1)
        lap_v = _grad2_4th(v, dx, 2) + _grad2_4th(v, dy, 1)
        lap_w = _grad2_4th(w, dx, 2) + _grad2_4th(w, dy, 1)
        if is3d:
            lap_u += _grad2_4th(u, dz, 0)
            lap_v += _grad2_4th(v, dz, 0)
            lap_w += _grad2_4th(w, dz, 0)

        # --- convective accelerations (u·∇)u ---
        conv_u = u * dudx + v * dudy + w * dudz
        conv_v = u * dvdx + v * dvdy + w * dvdz
        conv_w = u * dwdx + v * dwdy + w * dwdz

        # --- diagnostics ---
        div = dudx + dvdy + (dwdz if is3d else np.zeros_like(u))
        vort_z = dvdx - dudy
        vort_y = dudz - dwdx
        vort_x = dwdy - dvdz
        KE = 0.5 * (u ** 2 + v ** 2 + w ** 2)

        return pd.DataFrame({
            "window_id": snap.window_id,
            # raw fields
            "u": u.ravel(),  "v": v.ravel(),  "w": w.ravel(),  "p": p.ravel(),
            # first spatial derivatives
            "dudx": dudx.ravel(), "dudy": dudy.ravel(), "dudz": dudz.ravel(),
            "dvdx": dvdx.ravel(), "dvdy": dvdy.ravel(), "dvdz": dvdz.ravel(),
            "dwdx": dwdx.ravel(), "dwdy": dwdy.ravel(), "dwdz": dwdz.ravel(),
            "dpdx": dpdx.ravel(), "dpdy": dpdy.ravel(), "dpdz": dpdz.ravel(),
            # Laplacians
            "lap_u": lap_u.ravel(), "lap_v": lap_v.ravel(), "lap_w": lap_w.ravel(),
            # convective terms
            "conv_u": conv_u.ravel(), "conv_v": conv_v.ravel(), "conv_w": conv_w.ravel(),
            # derived scalars
            "div": div.ravel(),
            "vorticity_z": vort_z.ravel(),
            "vorticity_y": vort_y.ravel(),
            "vorticity_x": vort_x.ravel(),
            "KE": KE.ravel(),
        })
