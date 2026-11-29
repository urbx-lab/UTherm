"""Physical invariants and directional transport for the air-temperature solver."""

import pytest
import torch

from utherm.energy_balance.advection_diffusion import AdvectionDiffusionAirTemp, wind_to_raster_velocity


@pytest.mark.parametrize("bearing,row,col", [(0, 2, 0), (90, 0, -2), (180, -2, 0), (270, 0, 2)])
def test_meteorological_bearings_follow_raster_axes(device, bearing, row, col):
    vr, vc = wind_to_raster_velocity(2, bearing, device, 3, 4)
    torch.testing.assert_close(vr, torch.full_like(vr, row), atol=1e-6, rtol=0)
    torch.testing.assert_close(vc, torch.full_like(vc, col), atol=1e-6, rtol=0)


def test_scalar_direction_preserves_spatial_wind_speed(device):
    speed = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
    _, vc = wind_to_raster_velocity(speed, 270, device, 2, 2)
    torch.testing.assert_close(vc, speed)


def test_missing_bearing_and_speed_have_zero_velocity(device):
    speed = torch.tensor([[2.0, float("nan")]], device=device)
    bearing = torch.tensor([[float("nan"), 90.0]], device=device)
    vr, vc = wind_to_raster_velocity(speed, bearing, device, 1, 2)
    assert torch.count_nonzero(vr) == torch.count_nonzero(vc) == 0


@pytest.mark.parametrize(
    "name,value",
    [
        ("rows", 0),
        ("cols", True),
        ("dx", 0),
        ("dt", -1),
        ("eddy_diffusivity", -1),
        ("courant", float("nan")),
        ("max_substeps", 0),
    ],
)
def test_invalid_numerical_controls_fail_before_allocating(name, value, device):
    options = dict(rows=9, cols=9, dx=1.0, device=device)
    options[name] = value
    with pytest.raises(ValueError, match=name):
        AdvectionDiffusionAirTemp(**options)


def test_uniform_equilibrium_and_mask_are_preserved(device):
    model = AdvectionDiffusionAirTemp(9, 9, 1, device, dt=2)
    zeros = torch.zeros((9, 9), device=device)
    valid = torch.ones((9, 9), dtype=torch.bool, device=device)
    valid[4, 4] = False
    surface = torch.full_like(zeros, 300.0)
    surface[4, 4] = float("nan")
    out = model.step(300, zeros, zeros, surface, zeros, zeros, valid)
    assert torch.isnan(out[4, 4])
    torch.testing.assert_close(out[valid], torch.full_like(out[valid], 300.0))


def test_west_wind_transports_cool_air_east(device):
    model = AdvectionDiffusionAirTemp(9, 9, 1, device, dt=1, eddy_diffusivity=0)
    model.reset(300)
    model.T[4, 3] = 295
    zeros = torch.zeros_like(model.T)
    valid = torch.ones_like(zeros, dtype=torch.bool)
    vr, vc = wind_to_raster_velocity(1, 270, device, 9, 9)
    out = model.step(300, vr, vc, torch.full_like(zeros, 300), zeros, zeros, valid)
    assert out[4, 4].item() == pytest.approx(295, abs=1e-4)
    assert out[4, 3].item() == pytest.approx(300, abs=1e-4)


def test_diffusion_spreads_a_local_anomaly_without_overshoot(device):
    model = AdvectionDiffusionAirTemp(15, 15, 1, device, dt=1, eddy_diffusivity=1)
    field = torch.full((15, 15), 300.0, device=device)
    field[7, 7] = 310
    out = model._diffuse(field, 1.0)
    assert 300 < out[7, 7].item() < 310
    assert out[7, 8] > 300
    assert out.min() >= 299.9999
    assert out.max() <= 310


def test_surface_relaxation_is_bounded_and_retains_memory(device):
    model = AdvectionDiffusionAirTemp(9, 9, 1, device, dt=60, eddy_diffusivity=0)
    zeros = torch.zeros((9, 9), device=device)
    valid = torch.ones_like(zeros, dtype=torch.bool)
    first = model.step(300, zeros, zeros, zeros + 310, zeros + 10, zeros, valid)
    second = model.step(300, zeros, zeros, zeros + 310, zeros + 10, zeros, valid)
    assert 300 < first[4, 4] < second[4, 4] < 310
    assert torch.all(second[0] == 300)
    model.reset(300)
    torch.testing.assert_close(model.T, zeros + 300)


@pytest.mark.parametrize("wall_col", [40, 41])
def test_long_backtrace_does_not_tunnel_through_one_cell_wall(device, wall_col):
    model = AdvectionDiffusionAirTemp(16, 128, 1.0, device, dt=1.0, eddy_diffusivity=0.0)
    field = torch.full((16, 128), 300.0, device=device)
    field[:, :wall_col] = 295.0
    valid = torch.ones((16, 128), dtype=torch.bool, device=device)
    valid[:, wall_col] = False
    vr = torch.zeros((16, 128), device=device)
    vc = torch.full((16, 128), 64.0, device=device)
    out = model._advect(field, vr, vc, dt_sub=1.0, valid_mask=valid)
    assert out[:, wall_col + 1 :].min().item() == pytest.approx(300.0, abs=1e-4)
    assert out[:, wall_col + 1 :].max().item() == pytest.approx(300.0, abs=1e-4)


@pytest.mark.parametrize("wall_width", [1, 5])
def test_impermeable_wall_blocks_thermal_transport(device, wall_width):
    model = AdvectionDiffusionAirTemp(32, 80, 1.0, device, dt=600.0, eddy_diffusivity=2.0)
    ta_k = 303.15
    valid = torch.ones((32, 80), dtype=torch.bool, device=device)
    valid[:, 40 : 40 + wall_width] = False
    vr = torch.zeros((32, 80), device=device)
    vc = torch.full((32, 80), 2.0, device=device)
    tsfc = torch.full((32, 80), ta_k, device=device)
    tsfc[:, 10:35] = ta_k - 10.0
    httc = torch.full((32, 80), 20.0, device=device)
    vent = torch.full((32, 80), 5.0, device=device)
    out = model.step(ta_k, vr, vc, tsfc, httc, vent, valid)
    assert (out[16, 39] - ta_k).item() < -0.1
    leeward = out[2:30, 40 + wall_width : 78]
    assert (leeward - ta_k).abs().max().item() < 1e-3


def test_building_interior_does_not_create_artificial_cold_wake(device):
    model = AdvectionDiffusionAirTemp(50, 90, 1.0, device, dt=600.0, eddy_diffusivity=2.0)
    ta_k = 303.15
    valid = torch.ones((50, 90), dtype=torch.bool, device=device)
    valid[15:35, 35:55] = False
    vr = torch.zeros((50, 90), device=device)
    vc = torch.full((50, 90), 2.0, device=device)
    tsfc = torch.full((50, 90), ta_k + 10.0, device=device)
    httc = torch.full((50, 90), 20.0, device=device)
    vent = torch.full((50, 90), 5.0, device=device)
    out = model.step(ta_k, vr, vc, tsfc, httc, vent, valid)
    assert out[25, 57].item() >= out[5, 57].item() - 1e-2


@pytest.mark.parametrize("speed", [0.25, 1.0])
def test_advection_does_not_leak_between_corner_connected_cells(device, speed):
    model = AdvectionDiffusionAirTemp(
        7,
        7,
        1,
        device,
        dt=1,
        max_substeps=1,
        eddy_diffusivity=0,
    )
    valid = torch.zeros((7, 7), dtype=torch.bool, device=device)
    valid[2, 2] = valid[3, 3] = True
    model.reset(300)
    model.T[2, 2] = 295
    zeros = torch.zeros_like(model.T)
    result = model.step(300, zeros + speed, zeros + speed, zeros + 300, zeros, zeros, valid)
    assert result[3, 3].item() == 300


@pytest.mark.parametrize("flip_row", [False, True])
@pytest.mark.parametrize("flip_col", [False, True])
def test_unobstructed_backtrace_passes_a_convex_building_corner(device, flip_row, flip_col):
    """A path that only passes beside a building must not be stopped by its corner."""
    valid = torch.ones((15, 15), dtype=torch.bool, device=device)
    valid[7, 7] = False
    model = AdvectionDiffusionAirTemp(15, 15, 1, device)
    zeros = torch.zeros((15, 15), device=device)
    for d_row, d_col in ((2.4, 3.1), (3.1, 2.4), (3.0, 1.0), (1.0, 3.0), (2.0, 2.0)):
        sr, sc = (-1 if flip_row else 1), (-1 if flip_col else 1)
        vr, vc = zeros + sr * d_row, zeros + sc * d_col
        grid = model._build_advect_grid(vr, vc, 1.0, valid)[0]
        dep_row, dep_col = (grid[..., 1] + 1) * 7, (grid[..., 0] + 1) * 7
        for r in range(15):
            for c in range(15):
                end = (r - sr * d_row, c - sc * d_col)
                if not valid[r, c] or not all(0 <= e <= 14 for e in end):
                    continue
                # Exact segment/solid-square test (slab method), slightly enlarged.
                near, far = 0.0, 1.0
                for start, stop in ((r, end[0]), (c, end[1])):
                    t = sorted(((6.499 - start) / (stop - start), (7.501 - start) / (stop - start)))
                    near, far = max(near, t[0]), min(far, t[1])
                if near <= far:
                    continue
                assert dep_row[r, c].item() == pytest.approx(end[0], abs=1e-4)
                assert dep_col[r, c].item() == pytest.approx(end[1], abs=1e-4)


@pytest.mark.parametrize("diffusivity", [0.0, 2.0])
@pytest.mark.parametrize("mirrored", [False, True])
def test_diagonal_one_cell_wall_is_sealed(device, diffusivity, mirrored):
    n = 24
    row, col = torch.meshgrid(torch.arange(n, device=device), torch.arange(n, device=device), indexing="ij")
    if mirrored:
        col = n - 1 - col
    valid = row != col
    downwind = col > row
    field = torch.where(col < row, 1000.0, 0.0)
    model = AdvectionDiffusionAirTemp(n, n, 1, device, eddy_diffusivity=diffusivity)
    zeros = torch.zeros((n, n), device=device)
    for speed_row, speed_col in ((2.0, 2.0), (0.7, 2.3), (0.25, 0.25)):
        out = field.clone()
        vc = zeros + (-speed_col if mirrored else speed_col)
        for _ in range(10):
            out = model._advect(out, zeros - speed_row, vc, 1.0, valid)
            out = model._diffuse(out, 1.0, valid)
        # grid_sample coordinates round in float32, so allow one part per million.
        assert out[downwind].abs().max().item() < 1e-3


@pytest.mark.parametrize("dx", [2.0, 1.0, 0.5])
def test_masked_diffusion_conserves_heat_and_respects_bounds(device, dx):
    generator = torch.Generator().manual_seed(11)
    valid = (torch.rand((48, 40), generator=generator) > 0.25).to(device)
    field = (torch.rand((48, 40), generator=generator) * 10).to(device)
    model = AdvectionDiffusionAirTemp(48, 40, dx, device, eddy_diffusivity=2.0)
    out = field
    for _ in range(20):
        out = model._diffuse(out, 1.8, valid)
    assert not torch.equal(out[valid], field[valid])
    before, after = field[valid].cpu().double(), out[valid].cpu().double()
    assert after.sum().item() == pytest.approx(before.sum().item(), rel=1e-5)
    assert after.min() >= before.min() - 1e-4 and after.max() <= before.max() + 1e-4
    torch.testing.assert_close(out[~valid], field[~valid], rtol=0, atol=0)


def test_building_cell_inputs_cannot_affect_air(device):
    """Surface, conductance, wind, and stored state inside solids must be inert."""
    generator = torch.Generator().manual_seed(13)

    def sample():
        return torch.rand((30, 36), generator=generator).to(device)

    valid = sample() > 0.2
    base = [sample() * 6 - 3, sample() * 6 - 3, 280 + 40 * sample(), 30 * sample(), 10 * sample()]
    extremes = [50.0, -50.0, 1000.0, 500.0, 500.0]
    results = []
    for poison in (False, True):
        inputs = [
            torch.where(valid, b, torch.full_like(b, e)) if poison else b for b, e in zip(base, extremes, strict=True)
        ]
        model = AdvectionDiffusionAirTemp(30, 36, 1, device, dt=300)
        model.reset(300)
        if poison:
            model.T = torch.where(valid, model.T, torch.full_like(model.T, 310.0))
        for _ in range(2):
            out = model.step(300, *inputs, valid)
        results.append(out)
    torch.testing.assert_close(results[0][valid], results[1][valid], rtol=0, atol=0)
