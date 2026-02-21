# W_sine_grating_paramscans.py
# Calculates absorbance spectrum of a tungsten sine grating
# Scans grating period and grating aspect ratio
# Acoompanied by plot_paramscan.py, which loads the results and plots them.

# --- Import modules ---
import meep as mp
import numpy as np
import h5py


# --- Define parameters ---
# Substrate & material
# Drude model parameters for W in the IR, from Ordal 1985 (Table 13)
omega_p = 48400  # W plasma frequency ωp in cm-1
omega_tau = 433  # W scattering rate ωτ in cm-1
substrate_t = 0.5  # W substrate thickness (µm); skin depth ~20 nm

# Grating parameters to scan
grating_periods = np.arange(6.5, 12.5, 1)  # 7.5 – 13.5 µm in 1 µm steps
grating_aspects = np.arange(0.16, 0.24, 0.02)  # d/Λ = 0.16 – 0.22 in steps of 0.02

# Source
laser_wl = 10.6  # µm — CO₂ laser wavelength; source centre and plot marker
theta_deg = 0.0  # angle of incidence (degrees)
fcen = 1.0 / laser_wl  # source centre frequency (µm⁻¹)
df = 0.8 * fcen  # source bandwidth (µm⁻¹)

# Simulation & cell
resolution = 40  # px/µm — increase to 30–50 for publication runs
absorber_t = 4.0  # absorber thickness at top of cell (µm)
vac_gap = 2.0  # vacuum clearance above grating peaks (µm)
nfreq = 150  # spectral points across the bandwidth
boundary_layers = [mp.Absorber(absorber_t, direction=mp.Y, side=mp.High)]
k_point = mp.Vector3(np.sin(np.radians(theta_deg)) * fcen, 0, 0)  # Bloch wavevector


# --- Define MEEP sine_grating simulation run function ---
def sine_grating(grating_period, grating_aspect, flat=False):
    """Simulate absorbance of a W grating, normalised by an empty-cell reference run.

    flat=True: flat substrate only (no staircase grating), used as a baseline.
    flat=False: sinusoidal grating approximated by a staircase of N_layers slabs.
    """

    # Define MEEP medium. 1e4 converts cm-1 → µm-1.
    # sigma=1.0 gives the correct low-frequency limit of ε(ω) → 1 - ωp²/ω².
    tungsten = mp.Medium(
        epsilon=1,
        E_susceptibilities=[
            mp.DrudeSusceptibility(
                frequency=omega_p * 1e-4, gamma=omega_tau * 1e-4, sigma=1.0
            ),
        ],
    )

    # Grating geometry
    grating_depth = grating_aspect * grating_period  # µm
    sy = substrate_t + grating_depth + vac_gap + absorber_t  # total cell height
    y0 = substrate_t - sy / 2  # MEEP y-coordinate of grating base
    src_y = y0 + grating_depth + vac_gap * 0.6  # source: 60% up the vacuum gap
    flux_y = y0 + grating_depth + vac_gap * 0.25  # flux monitor: 25% up the vacuum gap

    # Define MEEP source, a Gaussian pulse in Hz polarisation, spanning the desired bandw.
    src_pt = mp.Vector3(0, src_y)
    sources = [
        mp.Source(
            mp.GaussianSource(frequency=fcen, fwidth=df),
            component=mp.Hz,
            center=src_pt,
            size=mp.Vector3(grating_period, 0),
        )
    ]

    # Define flux region above the grating, in the vacuum gap, to measure reflected power
    flux_region = mp.FluxRegion(
        center=mp.Vector3(0, flux_y), size=mp.Vector3(grating_period, 0)
    )

    decay = mp.stop_when_fields_decayed(50, mp.Hz, src_pt, 1e-3)

    # Reference run (empty cell) — gives incident flux for normalisation
    sim_ref = mp.Simulation(
        cell_size=mp.Vector3(grating_period, sy),
        geometry=[],
        boundary_layers=boundary_layers,
        k_point=k_point,
        resolution=resolution,
    )
    sim_ref.sources = sources
    inc_flux = sim_ref.add_flux(fcen, df, nfreq, flux_region)
    sim_ref.run(until_after_sources=decay)
    incident = np.array(mp.get_fluxes(inc_flux))
    wavelengths = 1.0 / np.array(mp.get_flux_freqs(inc_flux))

    # Build geometry: flat substrate, plus staircase grating if not flat
    geometry = [
        mp.Block(
            size=mp.Vector3(mp.inf, substrate_t, mp.inf),
            center=mp.Vector3(0, y0 - substrate_t / 2),
            material=tungsten,
        ),
    ]
    if not flat:
        # Cap N_layers so each staircase layer is at least one pixel thick;
        # sub-pixel layers produce numerical garbage in MEEP's Yee grid.
        N_layers = min(30, max(1, int(grating_depth * resolution)))
        dh = grating_depth / N_layers
        for i in range(N_layers):
            y_mid = (i + 0.5) * dh
            cos_arg = np.clip(2 * y_mid / grating_depth - 1, -1.0, 1.0)
            x_half = grating_period / (2 * np.pi) * np.arccos(cos_arg)
            slab_w = 2 * x_half
            if slab_w > 0:
                geometry.append(
                    mp.Block(
                        size=mp.Vector3(slab_w, dh, mp.inf),
                        center=mp.Vector3(0, y0 + y_mid, 0),
                        material=tungsten,
                    )
                )

    # Main run
    sim = mp.Simulation(
        cell_size=mp.Vector3(grating_period, sy),
        geometry=geometry,
        boundary_layers=boundary_layers,
        k_point=k_point,
        resolution=resolution,
    )
    sim.sources = sources
    flux_above = sim.add_flux(fcen, df, nfreq, flux_region)
    sim.run(until_after_sources=decay)
    phi_above = np.array(mp.get_fluxes(flux_above))
    absorbance = 1 - (phi_above - incident) / (-incident)

    return wavelengths, absorbance, grating_depth


if __name__ == "__main__":
    # --- Parameter scan ---
    results = {}

    # Flat W surface absorbance is independent of grating_aspect; run once at the smallest aspect.
    wavelengths_flat, absorbance_flat, _ = sine_grating(
        grating_periods[0], grating_aspects[0], flat=True
    )
    flat = {a: (wavelengths_flat, absorbance_flat) for a in grating_aspects}
    for grating_aspect in grating_aspects:
        results[grating_aspect] = []
        for grating_period in grating_periods:
            wavelengths, absorbance, grating_depth = sine_grating(
                grating_period, grating_aspect
            )
            print(
                f"aspect = {grating_aspect:.2f}  Λ = {grating_period:.1f} µm  "
                f"h = {grating_depth:.2f} µm  "
                f"peak A = {absorbance.max():.4f} at λ = {wavelengths[np.argmax(absorbance)]:.2f} µm"
            )
            results[grating_aspect].append((grating_period, wavelengths, absorbance))

    # --- Save results to HDF5 ---
    absorb_array = np.array(
        [[absorb for _, _, absorb in results[aspect]] for aspect in grating_aspects]
    )  # shape: (n_aspects, n_periods, nfreq)

    with h5py.File("results.h5", "w") as f:
        f.attrs["laser_wl"] = laser_wl
        f.attrs["fcen"] = fcen
        f.attrs["df"] = df
        f.create_dataset("wavelengths", data=wavelengths)
        f.create_dataset("grating_periods", data=grating_periods)
        f.create_dataset("grating_aspects", data=grating_aspects)
        f.create_dataset("absorbance_flat", data=absorbance_flat)
        f.create_dataset("absorbance", data=absorb_array)

    print("Results saved to results.h5")
