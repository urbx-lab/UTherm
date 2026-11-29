# Copyright (C) 2025-2026 Sashank Silwal
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the URock diagnostic wind field model (wind_field.py)."""

import math
import pytest
import torch

from utherm.wind_field import (
    WindFieldModel,
    WindFieldConfig,
    ZONE_OPEN,
    ZONE_WAKE,
    ZONE_DISPLACEMENT,
    ZONE_CAVITY,
    ZONE_CANYON,
    ZONE_BUILDING,
    Z_LEVELS,
    NZ,
)


# ── Helpers ──────────────────────────────────────────────────────

def _make_scene(device, rows=40, cols=40, bld_slice=None, bld_height=15.0, tree_slice=None, tree_height=8.0):
    """Create a simple urban scene with one building block and optional trees."""
    dem = torch.zeros(rows, cols, dtype=torch.float32, device=device)
    dsm = dem.clone()
    veg = torch.zeros(rows, cols, dtype=torch.float32, device=device)

    if bld_slice is None:
        # Default: 6x6 building in center
        bld_slice = (slice(17, 23), slice(17, 23))
    dsm[bld_slice] = bld_height

    if tree_slice is not None:
        veg[tree_slice] = tree_height

    return dsm, dem, veg


# ── Zone priority constants ──────────────────────────────────────

class TestZonePriorities:
    """Verify the zone priority ordering is correct (lower = higher priority)."""

    def test_open_is_lowest_priority(self):
        """ZONE_OPEN must be the highest number (lowest priority) so zones override it."""
        assert ZONE_OPEN > ZONE_WAKE
        assert ZONE_OPEN > ZONE_DISPLACEMENT
        assert ZONE_OPEN > ZONE_CAVITY
        assert ZONE_OPEN > ZONE_CANYON

    def test_canyon_is_highest_priority(self):
        assert ZONE_CANYON < ZONE_CAVITY
        assert ZONE_CANYON < ZONE_WAKE

    def test_cavity_overrides_wake(self):
        assert ZONE_CAVITY < ZONE_WAKE

    def test_building_blocks_all(self):
        """Buildings should block all non-canyon zones."""
        assert ZONE_BUILDING > ZONE_WAKE
        assert ZONE_BUILDING > ZONE_DISPLACEMENT
        assert ZONE_BUILDING > ZONE_CAVITY


# ── Wind field model init ────────────────────────────────────────

class TestWindFieldInit:

    def test_model_creates(self, device):
        dsm, dem, veg = _make_scene(device)
        cfg = WindFieldConfig()
        model = WindFieldModel(dsm, dem, veg, cfg, device)
        assert model.rows == 40
        assert model.cols == 40

    def test_building_detected(self, device):
        dsm, dem, veg = _make_scene(device, bld_height=15.0)
        cfg = WindFieldConfig()
        model = WindFieldModel(dsm, dem, veg, cfg, device)
        assert len(model._building_list) == 1
        assert model._building_list[0]['height'] == 15.0

    def test_no_buildings_when_flat(self, device):
        dem = torch.zeros(20, 20, dtype=torch.float32, device=device)
        dsm = dem.clone()
        veg = torch.zeros_like(dem)
        cfg = WindFieldConfig()
        model = WindFieldModel(dsm, dem, veg, cfg, device)
        assert len(model._building_list) == 0

    def test_small_buildings_filtered(self, device):
        """Buildings below min_building_area or min_building_height are excluded."""
        dem = torch.zeros(20, 20, dtype=torch.float32, device=device)
        dsm = dem.clone()
        # 1-pixel building (area < 4)
        dsm[10, 10] = 20.0
        veg = torch.zeros_like(dem)
        cfg = WindFieldConfig(min_building_area=4, min_building_height=2.0)
        model = WindFieldModel(dsm, dem, veg, cfg, device)
        assert len(model._building_list) == 0

    def test_input_shapes_must_match(self, device):
        dsm = torch.zeros(10, 10, device=device)
        dem = torch.zeros(9, 10, device=device)
        veg = torch.zeros_like(dsm)
        with pytest.raises(ValueError, match="input shapes differ"):
            WindFieldModel(dsm, dem, veg, WindFieldConfig(), device)

    @pytest.mark.parametrize("name", ["z_ref", "z_wind", "poisson_tol"])
    def test_positive_configuration_values_are_validated(self, name):
        values = {name: 0.0}
        with pytest.raises(ValueError, match=name):
            WindFieldConfig(**values)

    @pytest.mark.parametrize(
        "values",
        [
            {"min_wind_factor": float("nan")},
            {"max_wind_factor": float("inf")},
            {"min_wind_factor": 2.0, "max_wind_factor": 1.0},
        ],
    )
    def test_wind_factor_bounds_are_finite_and_ordered(self, values):
        with pytest.raises(ValueError, match="wind-factor bounds"):
            WindFieldConfig(**values)

    @pytest.mark.parametrize("name", ["poisson_iterations", "min_building_area"])
    def test_integer_configuration_rejects_boolean(self, name):
        with pytest.raises(ValueError, match=name):
            WindFieldConfig(**{name: True})


# ── Wind field computation ───────────────────────────────────────

class TestWindFieldCompute:

    def test_poisson_projection_reduces_divergence(self, device):
        """The mass-consistency projection must reduce, not amplify, divergence."""
        rows = cols = 20
        flat = torch.zeros(rows, cols, dtype=torch.float32, device=device)
        model = WindFieldModel(
            flat, flat, flat,
            WindFieldConfig(poisson_iterations=500, poisson_tol=1.0e-6), device,
        )
        generator = torch.Generator(device=device).manual_seed(2)
        u = torch.randn(NZ, rows, cols, generator=generator, device=device) * 0.2
        v = torch.randn(NZ, rows, cols, generator=generator, device=device) * 0.2
        w = torch.randn(NZ, rows, cols, generator=generator, device=device) * 0.05

        def divergence(u_field, v_field, w_field):
            value = torch.zeros_like(u_field)
            value[:, :, :-1] += u_field[:, :, 1:] - u_field[:, :, :-1]
            value[:, :-1, :] -= v_field[:, 1:, :] - v_field[:, :-1, :]
            for level in range(NZ - 1):
                dz = Z_LEVELS[level + 1] - Z_LEVELS[level]
                value[level] += (w_field[level + 1] - w_field[level]) / dz
            return value

        before = divergence(u, v, w)[1:-2, 2:-2, 2:-2].abs().mean()
        projected = model._solve_3d_poisson(u.clone(), v.clone(), w.clone())
        after = divergence(*projected)[1:-2, 2:-2, 2:-2].abs().mean()
        assert after < 0.05 * before
        assert model.last_poisson_iterations <= 500
        assert isinstance(model.last_poisson_converged, bool)
        assert math.isfinite(model.last_poisson_max_change)

    def test_returns_correct_shape(self, device):
        dsm, dem, veg = _make_scene(device)
        cfg = WindFieldConfig(poisson_iterations=10)
        model = WindFieldModel(dsm, dem, veg, cfg, device)
        speed, direction = model.compute_wind_field_uv(3.0, 225.0)
        assert speed.shape == (40, 40)
        assert direction.shape == (40, 40)

    def test_speed_nonnegative(self, device):
        dsm, dem, veg = _make_scene(device)
        cfg = WindFieldConfig(poisson_iterations=10)
        model = WindFieldModel(dsm, dem, veg, cfg, device)
        speed, _ = model.compute_wind_field_uv(3.0, 225.0)
        assert (speed >= 0).all()

    def test_building_pixels_zero_speed(self, device):
        dsm, dem, veg = _make_scene(device)
        cfg = WindFieldConfig(poisson_iterations=10)
        model = WindFieldModel(dsm, dem, veg, cfg, device)
        speed, direction = model.compute_wind_field_uv(3.0, 180.0)
        bld_mask = model.building_mask
        assert (speed[bld_mask] == 0.0).all()
        assert direction[bld_mask].isnan().all()

    def test_direction_in_range(self, device):
        dsm, dem, veg = _make_scene(device)
        cfg = WindFieldConfig(poisson_iterations=10)
        model = WindFieldModel(dsm, dem, veg, cfg, device)
        _, direction = model.compute_wind_field_uv(3.0, 225.0)
        valid = direction[~direction.isnan()]
        assert (valid >= 0).all()
        assert (valid < 360).all()

    def test_flat_terrain_uniform_direction(self, device):
        """No buildings → wind direction should be roughly uniform."""
        dem = torch.zeros(20, 20, dtype=torch.float32, device=device)
        dsm = dem.clone()
        veg = torch.zeros_like(dem)
        cfg = WindFieldConfig(poisson_iterations=10)
        model = WindFieldModel(dsm, dem, veg, cfg, device)
        _, direction = model.compute_wind_field_uv(3.0, 180.0)
        valid = direction[~direction.isnan()]
        # With no buildings, direction should be close to 180
        assert torch.abs(valid - 180.0).mean() < 5.0


# ── Zone assignment ──────────────────────────────────────────────

class TestZoneAssignment:

    def test_zones_actually_assigned(self, device):
        """With ZONE_OPEN=200, building zones should override open cells."""
        dsm, dem, veg = _make_scene(device, bld_height=15.0)
        cfg = WindFieldConfig(poisson_iterations=5)
        model = WindFieldModel(dsm, dem, veg, cfg, device)

        # Access internal zone assignment
        R, C = model.rows, model.cols
        u3d = torch.zeros((NZ, R, C), dtype=torch.float32, device=device)
        v3d = torch.zeros((NZ, R, C), dtype=torch.float32, device=device)
        w3d = torch.zeros((NZ, R, C), dtype=torch.float32, device=device)
        zone_priority = torch.full((NZ, R, C), ZONE_OPEN, dtype=torch.uint8, device=device)
        zone_priority[model._building_3d] = ZONE_BUILDING

        wind_dir_rad = math.radians(180.0)
        sin_wd = math.sin(wind_dir_rad)
        cos_wd = math.cos(wind_dir_rad)
        u_dir = -sin_wd
        v_dir = -cos_wd
        dr_dir = cos_wd
        dc_dir = -sin_wd

        model._compute_building_dimensions(wind_dir_rad)
        model._assign_building_zones(
            u3d, v3d, w3d, zone_priority,
            3.0, wind_dir_rad, u_dir, v_dir, dr_dir, dc_dir,
        )

        # There should be cells with zone priorities below ZONE_OPEN
        non_building = ~model._building_3d
        assigned = zone_priority[non_building] < ZONE_OPEN
        assert assigned.any(), "No zones were assigned — zone priority bug"

    def test_cavity_zone_behind_building(self, device):
        """Cavity zone should exist downwind of building."""
        dsm, dem, veg = _make_scene(device, rows=50, cols=50,
                                     bld_slice=(slice(20, 26), slice(22, 28)),
                                     bld_height=15.0)
        cfg = WindFieldConfig(poisson_iterations=5)
        model = WindFieldModel(dsm, dem, veg, cfg, device)

        R, C = model.rows, model.cols
        u3d = torch.zeros((NZ, R, C), dtype=torch.float32, device=device)
        v3d = torch.zeros((NZ, R, C), dtype=torch.float32, device=device)
        w3d = torch.zeros((NZ, R, C), dtype=torch.float32, device=device)
        zone_priority = torch.full((NZ, R, C), ZONE_OPEN, dtype=torch.uint8, device=device)
        zone_priority[model._building_3d] = ZONE_BUILDING

        # Wind from north (180° = from south in met convention... 0° = from north)
        wd = 0.0  # from north → wind travels south (row increases)
        wind_dir_rad = math.radians(wd)
        sin_wd = math.sin(wind_dir_rad)
        cos_wd = math.cos(wind_dir_rad)
        u_dir = -sin_wd
        v_dir = -cos_wd
        dr_dir = cos_wd
        dc_dir = -sin_wd

        model._compute_building_dimensions(wind_dir_rad)
        model._assign_building_zones(
            u3d, v3d, w3d, zone_priority,
            3.0, wind_dir_rad, u_dir, v_dir, dr_dir, dc_dir,
        )

        # Check downwind of building (south side, rows > 26) at ground level
        k = 1  # z=1.5m
        downwind_zones = zone_priority[k, 27:35, 22:28]
        has_cavity = (downwind_zones == ZONE_CAVITY).any()
        has_wake = (downwind_zones == ZONE_WAKE).any()
        assert has_cavity or has_wake, "No cavity or wake zone found behind building"


# ── Vegetation attenuation ───────────────────────────────────────

class TestVegetation:

    def test_trees_reduce_wind_speed(self, device):
        """Wind speed should be lower under tree canopy."""
        # Scene without trees
        dsm_no_tree, dem, _ = _make_scene(device, bld_slice=(slice(5, 8), slice(5, 8)),
                                           bld_height=10.0)
        veg_none = torch.zeros(40, 40, dtype=torch.float32, device=device)
        cfg = WindFieldConfig(poisson_iterations=10)
        model_no_tree = WindFieldModel(dsm_no_tree, dem, veg_none, cfg, device)
        speed_no_tree, _ = model_no_tree.compute_wind_field_uv(3.0, 225.0)

        # Scene with trees
        veg_trees = torch.zeros(40, 40, dtype=torch.float32, device=device)
        veg_trees[25:35, 25:35] = 8.0  # tree patch
        model_tree = WindFieldModel(dsm_no_tree.clone(), dem.clone(), veg_trees, cfg, device)
        speed_tree, _ = model_tree.compute_wind_field_uv(3.0, 225.0)

        # Mean speed in tree area should be lower
        tree_area = slice(25, 35), slice(25, 35)
        assert speed_tree[tree_area].mean() < speed_no_tree[tree_area].mean()

    def test_attenuation_stops_above_canopy(self, device):
        flat = torch.zeros(12, 12, dtype=torch.float32, device=device)
        vegetation = torch.zeros_like(flat)
        vegetation[4:8, 4:8] = 8.0
        model = WindFieldModel(flat, flat, vegetation, WindFieldConfig(), device)
        u3d = torch.ones((NZ, 12, 12), dtype=torch.float32, device=device)
        v3d = torch.ones_like(u3d)
        model._apply_vegetation_attenuation(u3d, v3d)
        assert (u3d[3, 4:8, 4:8] < 1.0).all()  # z=5 m, inside canopy
        assert (v3d[4, 4:8, 4:8] < 1.0).all()  # z=8 m, canopy top
        assert (u3d[5, 4:8, 4:8] == 1.0).all()  # z=12 m, above canopy


# ── Direction caching ────────────────────────────────────────────

class TestCaching:

    def test_cache_reuses_for_similar_direction(self, device):
        dsm, dem, veg = _make_scene(device)
        cfg = WindFieldConfig(poisson_iterations=10, direction_cache_tol=5.0)
        model = WindFieldModel(dsm, dem, veg, cfg, device)

        speed1, dir1 = model.compute_wind_field_uv(3.0, 225.0)
        # Same direction within tolerance should use cache
        speed2, dir2 = model.compute_wind_field_uv(4.0, 226.0)

        # Cached result is scaled by speed ratio
        assert model._cached_wd == 225.0  # direction didn't change in cache
        # Speed should scale proportionally
        ratio = speed2.mean() / speed1.mean()
        expected_ratio = 4.0 / 3.0
        assert abs(ratio.item() - expected_ratio) < 0.2

        # A third identical request must not fall back to the original 3 m/s field.
        speed3, _ = model.compute_wind_field_uv(4.0, 226.0)
        assert torch.allclose(speed3, speed2)

    def test_cache_direction_difference_wraps_at_north(self, device):
        dsm, dem, veg = _make_scene(device)
        model = WindFieldModel(
            dsm,
            dem,
            veg,
            WindFieldConfig(poisson_iterations=10, direction_cache_tol=5.0),
            device,
        )
        model.compute_wind_field_uv(3.0, 359.0)
        model.compute_wind_field_uv(3.0, 1.0)
        assert model._cached_wd == 359.0

    def test_cache_invalidated_for_different_direction(self, device):
        dsm, dem, veg = _make_scene(device)
        cfg = WindFieldConfig(poisson_iterations=10, direction_cache_tol=5.0)
        model = WindFieldModel(dsm, dem, veg, cfg, device)

        model.compute_wind_field_uv(3.0, 225.0)
        assert model._cached_wd == 225.0

        # Direction change > tolerance → recompute
        model.compute_wind_field_uv(3.0, 90.0)
        assert model._cached_wd == 90.0


# ── Speed clamping ───────────────────────────────────────────────

class TestSpeedClamping:

    def test_speed_within_factor_bounds(self, device):
        dsm, dem, veg = _make_scene(device)
        cfg = WindFieldConfig(
            poisson_iterations=10,
            min_wind_factor=0.05,
            max_wind_factor=1.5,
        )
        model = WindFieldModel(dsm, dem, veg, cfg, device)
        ws = 3.0
        speed, _ = model.compute_wind_field_uv(ws, 225.0)

        # Non-building pixels should be within clamped range
        non_bld = ~model.building_mask
        ws_ped = ws * model._height_ratio
        assert (speed[non_bld] >= cfg.min_wind_factor * ws_ped - 1e-5).all()
        assert (speed[non_bld] <= cfg.max_wind_factor * ws_ped + 1e-5).all()

    def test_invalid_wind_inputs_are_rejected(self, device):
        dsm, dem, veg = _make_scene(device)
        model = WindFieldModel(dsm, dem, veg, WindFieldConfig(poisson_iterations=2), device)
        with pytest.raises(ValueError, match="ws_ref"):
            model.compute_wind_field_uv(-1.0, 180.0)
        with pytest.raises(ValueError, match="wd_deg"):
            model.compute_wind_field_uv(1.0, float("nan"))


# ── Street canyon direction, solid-face Poisson, and scale ───────

class TestCanyonPoissonAndScale:

    def test_canyon_flow_aligns_with_ambient_wind_and_reverses(self, device):
        """Parallel wind should flow along ambient direction and reverse under 180 deg."""
        R, C = 40, 40
        dem = torch.zeros((R, C), device=device)
        veg = torch.zeros((R, C), device=device)
        cfg = WindFieldConfig(poisson_iterations=200)

        # E-W canyon: buildings north (rows 10..16) and south (rows 23..29)
        dsm_ew = torch.zeros((R, C), device=device)
        dsm_ew[10:17, 8:33] = 15.0
        dsm_ew[23:30, 8:33] = 15.0
        m_ew = WindFieldModel(dsm_ew, dem, veg, cfg, device)

        sl_ew = (slice(17, 23), slice(12, 28))
        ws_w, wd_w = m_ew.compute_wind_field_uv(5.0, 270.0)  # wind from West -> flows East (+u)
        u_w = -ws_w * torch.sin(torch.deg2rad(wd_w))
        assert u_w[sl_ew].mean().item() > 0.3

        ws_e, wd_e = m_ew.compute_wind_field_uv(5.0, 90.0)   # wind from East -> flows West (-u)
        u_e = -ws_e * torch.sin(torch.deg2rad(wd_e))
        assert u_e[sl_ew].mean().item() < -0.3

        # Perpendicular wind (from North -> flows South) must not invent an E-W jet
        ws_n, wd_n = m_ew.compute_wind_field_uv(5.0, 0.0)
        u_n = -ws_n * torch.sin(torch.deg2rad(wd_n))
        v_n = -ws_n * torch.cos(torch.deg2rad(wd_n))
        assert abs(u_n[sl_ew].mean().item()) < 0.05
        assert v_n[sl_ew].mean().item() > 0.05  # street-level return flow toward upwind North wall

        # N-S canyon: buildings west (cols 10..16) and east (cols 23..29)
        dsm_ns = torch.zeros((R, C), device=device)
        dsm_ns[8:33, 10:17] = 15.0
        dsm_ns[8:33, 23:30] = 15.0
        m_ns = WindFieldModel(dsm_ns, dem, veg, cfg, device)

        sl_ns = (slice(12, 28), slice(17, 23))
        ws_from_n, wd_from_n = m_ns.compute_wind_field_uv(5.0, 0.0)   # flows South (-v)
        v_from_n = -ws_from_n * torch.cos(torch.deg2rad(wd_from_n))
        assert v_from_n[sl_ns].mean().item() < -0.3

        ws_from_s, wd_from_s = m_ns.compute_wind_field_uv(5.0, 180.0) # flows North (+v)
        v_from_s = -ws_from_s * torch.cos(torch.deg2rad(wd_from_s))
        assert v_from_s[sl_ns].mean().item() > 0.3

    def test_poisson_zeroes_solid_face_normal_flow_and_divergence(self, device):
        """Solid-adjacent staggered faces must have zero normal flow and interior div ~ 0."""
        from utherm.wind_field import NZ, Z_LEVELS

        R, C = 32, 32
        dsm = torch.zeros((R, C), device=device)
        dsm[11:21, 11:21] = 15.0
        # float32 round-off stalls the update near 1.6e-5 on this scene.
        cfg = WindFieldConfig(poisson_iterations=1000, poisson_tol=5e-5)
        model = WindFieldModel(dsm, torch.zeros_like(dsm), torch.zeros_like(dsm), cfg, device)

        # Initialize uniform 1.0 m/s everywhere including on solid building faces.
        u = torch.ones((NZ, R, C), device=device)
        v = torch.ones((NZ, R, C), device=device)
        w = torch.ones((NZ, R, C), device=device)
        u, v, w = model._solve_3d_poisson(u, v, w)

        air = ~model._building_3d
        solid_fx = ~(air[:, :, 1:] & air[:, :, :-1])
        solid_fy = ~(air[:, 1:, :] & air[:, :-1, :])
        solid_fz = ~(air[1:] & air[:-1])
        assert u[:, :, 1:][solid_fx].abs().max().item() == 0.0
        assert v[:, 1:, :][solid_fy].abs().max().item() == 0.0
        assert w[1:][solid_fz].abs().max().item() == 0.0

        # Check exact discrete divergence across uniform and stretched vertical levels.
        div = torch.zeros_like(u)
        div[:, :, :-1] += u[:, :, 1:] - u[:, :, :-1]
        div[:, :-1, :] -= v[:, 1:, :] - v[:, :-1, :]
        for k in range(NZ - 1):
            div[k] += (w[k + 1] - w[k]) / (Z_LEVELS[k + 1] - Z_LEVELS[k])
        interior = torch.zeros((NZ, R, C), dtype=torch.bool, device=device)
        interior[:-1, 1:-1, 1:-1] = True
        interior &= air
        assert w[0].abs().max().item() == 0.0
        assert model.last_poisson_converged
        assert div[interior].abs().max().item() < 1e-4

    @pytest.mark.parametrize("scene", ["block", "courtyard", "canyon", "tower"])
    @pytest.mark.parametrize("scale", [0.5, 1.0])
    def test_full_wind_field_is_sealed_at_the_ground(self, device, scene, scale, monkeypatch):
        """No air may cross the ground or vanish in the near-ground layer."""
        from utherm.wind_field import Z_LEVELS

        dsm = torch.zeros((40, 40), device=device)
        if scene == "block":
            dsm[15:25, 14:27] = 15.0
        elif scene == "courtyard":
            dsm[10:30, 10:30] = 12.0
            dsm[15:25, 15:25] = 0.0
        elif scene == "canyon":
            dsm[8:16, 8:32] = 18.0
            dsm[24:32, 8:32] = 18.0
        else:
            dsm[16:24, 16:24] = 80.0

        solve = WindFieldModel._solve_3d_poisson
        fields = []

        def record(self, u, v, w):
            fields.append([f.clone().cpu().double() for f in (u, v, w)])
            solved = solve(self, u, v, w)
            fields.append([f.clone().cpu().double() for f in solved])
            return solved

        monkeypatch.setattr(WindFieldModel, "_solve_3d_poisson", record)
        model = WindFieldModel(
            dsm, torch.zeros_like(dsm), torch.zeros_like(dsm), WindFieldConfig(), device, scale=scale,
        )
        speed = model.compute_wind_field(4.0, 300.0)
        (initial_u, _, initial_w), (u, v, w) = fields

        # The zone parameterisation prescribes vertical flow at z = 0, so this is not vacuous.
        assert initial_w[0].abs().max().item() > 0.05
        assert w[0].abs().max().item() == 0.0
        assert torch.isfinite(speed).all()

        # The lid stays open (lambda = 0), so the projection leaves its tangential flow alone.
        if scene != "tower":  # the tower pierces the lid
            torch.testing.assert_close(u[-1], initial_u[-1], rtol=0, atol=0)

        air = ~model._building_3d[0].cpu()[1:-1, 1:-1]
        dx, dz = 1.0 / scale, Z_LEVELS[1] - Z_LEVELS[0]
        outflow = (u[0, 1:-1, 2:] - u[0, 1:-1, 1:-1] - v[0, 2:, 1:-1] + v[0, 1:-1, 1:-1]) / dx
        residual = (outflow + (w[1] - w[0])[1:-1, 1:-1] / dz)[air]
        assert outflow[air].abs().max().item() > 0.1
        assert residual.abs().max().item() < 5e-4

    def test_scale_converts_pixel_dimensions_to_metres(self, device):
        """A 10x10 m building at 1 m vs 2 m resolution should have equal physical L_eff and Lr."""
        dsm_1m = torch.zeros((40, 40), device=device)
        dsm_1m[15:25, 15:25] = 15.0
        dsm_2m = torch.zeros((20, 20), device=device)
        dsm_2m[7:12, 7:12] = 15.0
        cfg = WindFieldConfig(poisson_iterations=10)
        m1 = WindFieldModel(dsm_1m, torch.zeros_like(dsm_1m), torch.zeros_like(dsm_1m), cfg, device, scale=1.0)
        m2 = WindFieldModel(dsm_2m, torch.zeros_like(dsm_2m), torch.zeros_like(dsm_2m), cfg, device, scale=0.5)
        m1._compute_building_dimensions(math.radians(270.0))
        m2._compute_building_dimensions(math.radians(270.0))
        assert m1._building_list[0]["L_eff"] == pytest.approx(m2._building_list[0]["L_eff"], rel=1e-5)
        assert m1._building_list[0]["Lr"] == pytest.approx(m2._building_list[0]["Lr"], rel=1e-5)

        with pytest.raises(ValueError, match="scale"):
            WindFieldModel(dsm_2m, torch.zeros_like(dsm_2m), torch.zeros_like(dsm_2m), cfg, device, scale=0.0)
