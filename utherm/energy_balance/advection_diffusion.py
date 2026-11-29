# Copyright (C) 2025-2026 Sashank Silwal
# SPDX-License-Identifier: GPL-3.0-or-later
"""Prognostic canopy-layer air-temperature field — advection–diffusion solver.

This is a spatial numerical extension of a well-mixed canyon box
(``canyon.solve_canyon_air_temperature_coupled``). Where VTUF integrates a single
scalar ``Tcan`` for the whole domain, and TARGET (in ``utci_process``) diagnoses each
pixel independently as an algebraic blend of its own surface temperature and the
forcing, this module evolves a 2-D air-temperature field ``T(x, y)`` that is
**transported** by the raster wind diagnostic:

    ∂T/∂t + u·∂T/∂x + v·∂T/∂y = K·∇²T + [ Σ_i httc_i (Tsfc_i − T) + c_top (Ta − T) ] / (ρ cp h)
       │        │                  │              │                       │
     storage  advection         turbulent    surface facet source     canyon-top venting
                (raster u,v)     diffusion    (ground + canopy leaf)   to free-stream Ta

The advection term is the whole point: it is the only mechanism by which a park's cool
air is carried *downwind* into a plume. TARGET and VTUF have no ``u·∇T`` and therefore
cannot produce one. The source term reuses exactly the per-pixel conductances and
surface/leaf temperatures the energy balance already computes, so this introduces a new
transport *operator*, not new surface physics.

Numerics (per outer meteorological step, sub-cycled internally):
  1. Semi-Lagrangian advection — unconditionally stable, so the sub-step is set by
     *accuracy* (a Courant target) and by the explicit-diffusion limit, not by a CFL
     blow-up condition. Implemented as a single ``grid_sample`` back-trace on GPU.
  2. Gaussian-kernel diffusion approximating horizontal mixing with an eddy
     diffusivity ``K``.
  3. Implicit per-pixel source relaxation — unconditionally stable and bounded: the
     updated pixel is a conductance-weighted average of ``T``, the facet ``Tsfc`` and the
     free-stream ``Ta`` (the same implicit trick that makes VTUF non-runaway).

Inflow boundary condition: the outermost ring is pinned to the free-stream ``Ta`` each
sub-step, i.e. air entering the domain is at background temperature. The production
domain carries a 200 m buffer, so pinning the edge is harmless to the analysis area.

The field ``self.T`` persists between outer steps — this is the prognostic *memory*
that neither TARGET (memoryless) fully has.
"""

import math

import torch
import torch.nn.functional as F

from .physics import AIR_DENSITY, AIR_SPECIFIC_HEAT


def wind_to_raster_velocity(speed, direction, device, rows, cols):
    """Convert (speed, meteorological-direction) to raster-frame (vel_row, vel_col) in m/s.

    Met convention: ``direction`` is the compass bearing the wind blows *from*
    (0 = from North, 90 = from East). Wind *travel* is the opposite bearing. In raster
    coordinates row+ points South and col+ points East, giving:

        vel_row = +speed · cos(dir)      (North-source wind → travels South → +row)
        vel_col = −speed · sin(dir)      (West-source  wind → travels East  → +col)

    Accepts tensor fields (per-pixel URock wind) or Python scalars (uniform met wind);
    scalars are broadcast to a full ``(rows, cols)`` field. NaNs (building pixels) → 0.
    """
    sp = torch.broadcast_to(torch.as_tensor(speed, dtype=torch.float32, device=device), (rows, cols))
    bearing = torch.broadcast_to(torch.as_tensor(direction, dtype=torch.float32, device=device), (rows, cols))
    valid = torch.isfinite(sp) & torch.isfinite(bearing)
    sp = torch.where(valid, sp, torch.zeros_like(sp))
    dir_rad = torch.deg2rad(torch.where(valid, bearing, torch.zeros_like(bearing)))
    return sp * torch.cos(dir_rad), -sp * torch.sin(dir_rad)


class AdvectionDiffusionAirTemp:
    """Semi-Lagrangian advection + diffusion + implicit-source air-temperature field.

    All state is a GPU tensor and persists between outer timesteps. One instance per tile.
    """

    def __init__(
        self,
        rows: int,
        cols: int,
        dx: float,
        device,
        mixing_depth: float = 6.0,       # h — effective canopy air-column depth (m)
        eddy_diffusivity: float = 2.0,   # K — horizontal turbulent diffusivity (m²/s)
        dt: float = 3600.0,              # outer meteorological step (s)
        courant: float = 1.0,            # advection sub-step Courant target (accuracy)
        diff_courant: float = 0.5,       # diffusion sub-step target (Gaussian is stable)
        max_substeps: int = 2000,        # accuracy cap: back-trace jump ≈ dt_sub·|u|/dx cells
        clamp_delta: float = 15.0,       # hard bound |T − Ta| (K) — physical safety net
    ):
        for name, value in (("rows", rows), ("cols", cols), ("max_substeps", max_substeps)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name, value in (
            ("dx", dx), ("mixing_depth", mixing_depth), ("dt", dt),
            ("courant", courant), ("diff_courant", diff_courant), ("clamp_delta", clamp_delta),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(eddy_diffusivity) or eddy_diffusivity < 0:
            raise ValueError("eddy_diffusivity must be finite and nonnegative")
        self.rows = rows
        self.cols = cols
        self.dx = max(float(dx), 1e-6)
        self.device = device
        self.h = max(float(mixing_depth), 0.5)
        self.K = max(float(eddy_diffusivity), 0.0)
        self.dt = float(dt)
        self.courant = float(courant)
        self.diff_courant = float(diff_courant)
        self.max_substeps = int(max_substeps)
        self.clamp_delta = float(clamp_delta)
        self.rho_cp = AIR_DENSITY * AIR_SPECIFIC_HEAT

        self.T = None  # (rows, cols) K — persistent field state

        # Normalised base grid for grid_sample back-trace (x=col, y=row in [-1, 1]).
        ys = torch.arange(rows, device=device, dtype=torch.float32)
        xs = torch.arange(cols, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self._grid_row = gy  # (rows, cols) row index
        self._grid_col = gx  # (rows, cols) col index

    def reset(self, ta_k: float):
        """Initialise the field to a uniform free-stream temperature (K)."""
        self.T = torch.full((self.rows, self.cols), float(ta_k),
                            dtype=torch.float32, device=self.device)

    def _n_substeps(self, max_speed: float) -> int:
        """Sub-step count from advection + diffusion *accuracy* (not stability).

        Semi-Lagrangian advection and Gaussian diffusion are both unconditionally stable,
        so the sub-step is chosen only to resolve (a) the wind's Courant number and (b) the
        interleaving of source pickup with transport — never a blow-up limit.
        """
        dt_adv = self.courant * self.dx / max(max_speed, 1e-3)
        dt_diff = self.diff_courant * self.dx * self.dx / max(self.K, 1e-6) if self.K > 0 else self.dt
        dt_sub = min(dt_adv, dt_diff, self.dt)
        n = int(math.ceil(self.dt / max(dt_sub, 1e-6)))
        return max(1, min(n, self.max_substeps))

    def _gaussian_kernel(self, sigma_cells: float) -> tuple[torch.Tensor, int]:
        """1-D separable Gaussian kernel for a diffusion length of `sigma_cells` pixels."""
        radius = int(min(math.ceil(3.0 * sigma_cells), 40))
        x = torch.arange(-radius, radius + 1, device=self.device, dtype=torch.float32)
        k = torch.exp(-x * x / (2.0 * sigma_cells * sigma_cells))
        return (k / k.sum()), radius

    def _build_advect_grid(
        self,
        vel_row: torch.Tensor,
        vel_col: torch.Tensor,
        dt_sub: float,
        valid_mask: torch.Tensor | None = None,
        *,
        _has_obstacles: bool | None = None,
    ) -> torch.Tensor:
        """Build normalised ``grid_sample`` back-trace coordinates.

        When ``valid_mask`` contains obstacles (buildings), clips each
        back-trajectory to the domain box and marches at <= 0.5 cell per step,
        halting before any solid cell so long back-traces cannot tunnel across
        thin (1-cell) building walls.
        """
        d_row = vel_row * dt_sub / self.dx
        d_col = vel_col * dt_sub / self.dx
        has_obstacles = (
            _has_obstacles if _has_obstacles is not None
            else (valid_mask is not None and not bool(valid_mask.all()))
        )
        if not has_obstacles:
            dep_row = self._grid_row - d_row
            dep_col = self._grid_col - d_col
        else:
            # Clip displacement to the domain bounds [0, R-1] x [0, C-1] so ray
            # march length is bounded by max(rows, cols) even for large dt_sub.
            s_row = torch.ones_like(d_row)
            pos_r = d_row > 1e-6
            neg_r = d_row < -1e-6
            s_row = torch.where(pos_r, self._grid_row / d_row.clamp(min=1e-6), s_row)
            s_row = torch.where(
                neg_r, (self._grid_row - (self.rows - 1)) / d_row.clamp(max=-1e-6), s_row,
            )
            s_col = torch.ones_like(d_col)
            pos_c = d_col > 1e-6
            neg_c = d_col < -1e-6
            s_col = torch.where(pos_c, self._grid_col / d_col.clamp(min=1e-6), s_col)
            s_col = torch.where(
                neg_c, (self._grid_col - (self.cols - 1)) / d_col.clamp(max=-1e-6), s_col,
            )
            s_clip = torch.minimum(torch.ones_like(d_row), torch.minimum(s_row, s_col)).clamp(0.0, 1.0)
            d_row_c = d_row * s_clip
            d_col_c = d_col * s_clip

            max_cells = float(
                torch.maximum(d_row_c.abs(), d_col_c.abs()).max().item()
            )
            # Step <= 0.5 cells per sample so no 1-cell wall can be skipped.
            n_ray = max(2, int(math.ceil(2.0 * max_cells))) if max_cells > 1e-6 else 1
            s_ok = torch.zeros_like(d_row_c)
            blocked = ~valid_mask
            last_row = self._grid_row.long()
            last_col = self._grid_col.long()
            for k in range(1, n_ray + 1):
                s = k / n_ray
                rr = torch.round(self._grid_row - s * d_row_c).long().clamp(0, self.rows - 1)
                cc = torch.round(self._grid_col - s * d_col_c).long().clamp(0, self.cols - 1)
                step_air = valid_mask[rr, cc]
                diagonal = (rr != last_row) & (cc != last_col)
                # A diagonal move is sealed only when both shared neighbours are solid;
                # one open neighbour is a face-connected route past a building corner.
                corner_open = valid_mask[last_row, cc] | valid_mask[rr, last_col]
                blocked = blocked | ~step_air | (diagonal & ~corner_open)
                last_row, last_col = rr, cc
                s_ok = torch.where(blocked, s_ok, torch.full_like(s_ok, s))
            dep_row = self._grid_row - s_ok * d_row_c
            dep_col = self._grid_col - s_ok * d_col_c
            # Bilinear sampling can also pull from a disconnected diagonal
            # even when the trajectory itself stays in the original air cell.
            near_row = dep_row.round().long().clamp(0, self.rows - 1)
            near_col = dep_col.round().long().clamp(0, self.cols - 1)
            far_row = (near_row + (dep_row - near_row).sign().long()).clamp(0, self.rows - 1)
            far_col = (near_col + (dep_col - near_col).sign().long()).clamp(0, self.cols - 1)
            disconnected = (
                valid_mask[far_row, far_col]
                & ~valid_mask[near_row, far_col]
                & ~valid_mask[far_row, near_col]
            )
            dep_row = torch.where(disconnected, near_row.to(dep_row.dtype), dep_row)
            dep_col = torch.where(disconnected, near_col.to(dep_col.dtype), dep_col)
        gx = 2.0 * dep_col / max(self.cols - 1, 1) - 1.0
        gy = 2.0 * dep_row / max(self.rows - 1, 1) - 1.0
        return torch.stack((gx, gy), dim=-1).unsqueeze(0)  # (1, R, C, 2)

    def _advect(
        self,
        field: torch.Tensor,
        vel_row,
        vel_col,
        dt_sub: float,
        valid_mask: torch.Tensor | None = None,
        *,
        _grid: torch.Tensor | None = None,
        _valid_f: torch.Tensor | None = None,
        _has_obstacles: bool | None = None,
    ) -> torch.Tensor:
        """One semi-Lagrangian back-trace step (impermeable when valid_mask has obstacles)."""
        has_obstacles = (
            _has_obstacles if _has_obstacles is not None
            else (valid_mask is not None and not bool(valid_mask.all()))
        )
        grid = _grid if _grid is not None else self._build_advect_grid(
            vel_row, vel_col, dt_sub, valid_mask if has_obstacles else None,
            _has_obstacles=has_obstacles,
        )
        if not has_obstacles:
            inp = field.unsqueeze(0).unsqueeze(0)          # (1, 1, R, C)
            out = F.grid_sample(inp, grid, mode="bilinear",
                                padding_mode="border", align_corners=True)
            return out.squeeze(0).squeeze(0)

        vf = _valid_f if _valid_f is not None else valid_mask.float()
        inp = torch.stack((field * vf, vf), dim=0).unsqueeze(0)  # (1, 2, R, C)
        sampled = F.grid_sample(inp, grid, mode="bilinear",
                                padding_mode="border", align_corners=True).squeeze(0)
        num, den = sampled[0], sampled[1]
        out = torch.where(valid_mask & (den > 1e-6), num / den.clamp(min=1e-6), field)
        return out

    def _build_masked_diffusion_coefficients(
        self, alpha: float, valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """Cache two face coefficients per cell for bounded-memory zero-flux diffusion."""
        n_passes = max(1, int(math.ceil(alpha / 4.5)))
        alpha_pass = alpha / n_passes
        n_axis_steps = max(1, int(math.ceil(alpha_pass / 0.45)))
        a = alpha_pass / n_axis_steps
        cx = (valid_mask[:, 1:] & valid_mask[:, :-1]).float().mul_(a)
        cy = (valid_mask[1:, :] & valid_mask[:-1, :]).float().mul_(a)
        return cx, cy, n_axis_steps, n_passes

    def _diffuse(
        self,
        field: torch.Tensor,
        dt_sub: float,
        valid_mask: torch.Tensor | None = None,
        *,
        _has_obstacles: bool | None = None,
        _masked_coefficients: tuple[torch.Tensor, torch.Tensor, int, int] | None = None,
    ) -> torch.Tensor:
        """Horizontal diffusion step.

        On open domains (no building obstacles), uses a fast separable Gaussian
        blur approximating the Green's function of ∂T/∂t = K∇²T. When buildings
        are present, applies separable 1D zero-flux finite-volume steps
        over air-to-air faces so heat cannot leak across solid building walls.
        """
        if self.K <= 0.0:
            return field

        has_obstacles = (
            _has_obstacles if _has_obstacles is not None
            else (valid_mask is not None and not bool(valid_mask.all()))
        )
        if not has_obstacles:
            sigma_cells = math.sqrt(2.0 * self.K * dt_sub) / self.dx
            if sigma_cells < 0.15:  # sub-pixel: negligible, skip
                return field
            kern, r = self._gaussian_kernel(sigma_cells)
            inp = field.unsqueeze(0).unsqueeze(0)
            inp = F.pad(inp, (r, r, 0, 0), mode="replicate")
            inp = F.conv2d(inp, kern.view(1, 1, 1, -1))
            inp = F.pad(inp, (0, 0, r, r), mode="replicate")
            inp = F.conv2d(inp, kern.view(1, 1, -1, 1))
            return inp.squeeze(0).squeeze(0)

        alpha = self.K * dt_sub / (self.dx * self.dx)
        if alpha < 1e-6:
            return field

        if _masked_coefficients is None:
            _masked_coefficients = self._build_masked_diffusion_coefficients(alpha, valid_mask)
        cx, cy, n_axis_steps, n_passes = _masked_coefficients

        T = field.clone()
        for _ in range(n_passes):
            for _ in range(n_axis_steps):
                flux_x = (T[:, 1:] - T[:, :-1]).mul_(cx)
                T[:, :-1].add_(flux_x)
                T[:, 1:].sub_(flux_x)
            for _ in range(n_axis_steps):
                flux_y = (T[1:, :] - T[:-1, :]).mul_(cy)
                T[:-1, :].add_(flux_y)
                T[1:, :].sub_(flux_y)
        return T

    def step(
        self,
        ta_k: float,
        vel_row: torch.Tensor,
        vel_col: torch.Tensor,
        tsfc_pix: torch.Tensor,   # (R, C) K — per-pixel facet surface/leaf temperature
        httc_pix: torch.Tensor,   # (R, C) W/m²/K — per-pixel facet conductance
        vent_cond: torch.Tensor,  # (R, C) W/m²/K — canyon-top venting conductance to Ta
        valid_mask: torch.Tensor, # (R, C) bool — True on air (ground) pixels
    ) -> torch.Tensor:
        """Advance the air-temperature field one outer meteorological step.

        Returns the updated ``(R, C)`` field in Kelvin (NaN on invalid pixels).
        """
        if self.T is None:
            self.reset(ta_k)

        has_obstacles = not bool(valid_mask.all())

        # Zero velocity on building cells.
        vr = torch.where(valid_mask, vel_row, torch.zeros_like(vel_row))
        vc = torch.where(valid_mask, vel_col, torch.zeros_like(vel_col))
        vr = torch.nan_to_num(vr, nan=0.0)
        vc = torch.nan_to_num(vc, nan=0.0)

        max_speed = float(torch.sqrt(vr * vr + vc * vc).max().item()) if valid_mask.any() else 0.0
        n = self._n_substeps(max_speed)
        dt_sub = self.dt / n

        # Sanitise source inputs and disable relaxation on building cells so
        # solid obstacles never act as free-stream Ta sinks.
        tsfc = torch.nan_to_num(tsfc_pix, nan=ta_k)
        httc = torch.nan_to_num(httc_pix, nan=0.0).clamp(0.0, 500.0)
        vent = torch.nan_to_num(vent_cond, nan=0.0).clamp(0.0, 500.0)
        if has_obstacles:
            httc = torch.where(valid_mask, httc, torch.zeros_like(httc))
            vent = torch.where(valid_mask, vent, torch.zeros_like(vent))
        a = dt_sub / (self.rho_cp * self.h)

        # Pre-compute constant transport geometry once for all sub-steps so the
        # inner loop executes with zero host-device synchronisations.
        adv_grid = self._build_advect_grid(
            vr, vc, dt_sub, valid_mask if has_obstacles else None,
            _has_obstacles=has_obstacles,
        )
        valid_f = valid_mask.float() if has_obstacles else None
        masked_coefficients = None
        if has_obstacles and self.K > 0.0:
            alpha = self.K * dt_sub / (self.dx * self.dx)
            if alpha >= 1e-6:
                masked_coefficients = self._build_masked_diffusion_coefficients(alpha, valid_mask)

        T = self.T
        lo, hi = ta_k - self.clamp_delta, ta_k + self.clamp_delta
        for _ in range(n):
            T = self._advect(
                T, vr, vc, dt_sub, valid_mask if has_obstacles else None,
                _grid=adv_grid, _valid_f=valid_f, _has_obstacles=has_obstacles,
            )
            T = self._diffuse(
                T, dt_sub, valid_mask if has_obstacles else None,
                _has_obstacles=has_obstacles,
                _masked_coefficients=masked_coefficients,
            )
            # Implicit source relaxation toward conductance-weighted (Tsfc, Ta).
            T = (T + a * (httc * tsfc + vent * ta_k)) / (1.0 + a * (httc + vent))
            # Inflow boundary: outermost ring carries the free-stream.
            T[0, :] = ta_k
            T[-1, :] = ta_k
            T[:, 0] = ta_k
            T[:, -1] = ta_k
            T = T.clamp(lo, hi)

        if has_obstacles:
            T = torch.where(valid_mask, T, torch.full_like(T, float(ta_k)))
        self.T = T
        out = torch.where(valid_mask, T, torch.full_like(T, float("nan")))
        return out
