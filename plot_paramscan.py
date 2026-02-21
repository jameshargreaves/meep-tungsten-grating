import h5py
import numpy as np
import matplotlib.pyplot as plt

# --- Load results ---
with h5py.File("results.h5", "r") as f:
    laser_wl        = f.attrs["laser_wl"]
    fcen            = f.attrs["fcen"]
    df              = f.attrs["df"]
    wavelengths     = f["wavelengths"][:]
    grating_periods = f["grating_periods"][:]
    grating_aspects = f["grating_aspects"][:]
    absorbance_flat = f["absorbance_flat"][:]
    absorbance      = f["absorbance"][:]   # shape: (n_aspects, n_periods, nfreq)


# --- Plot ---
def plot_paramscan(absorbance, absorbance_flat, wavelengths,
                   grating_aspects, grating_periods):
    colors = plt.cm.viridis(np.linspace(0, 1, len(grating_periods)))
    fig, axes = plt.subplots(2, 2, figsize=(10, 10), sharex=True, sharey=True)

    for ax, (i, grating_aspect) in zip(axes.flat, enumerate(grating_aspects)):
        ax.plot(
            wavelengths,
            absorbance_flat,
            color="black",
            linestyle="--",
            linewidth=1.5,
            label="Flat W surface",
        )
        for j, (grating_period, color) in enumerate(zip(grating_periods, colors)):
            ax.plot(
                wavelengths,
                absorbance[i, j],
                color=color,
                linewidth=1.1,
                label=f"Λ = {grating_period:.1f} µm",
            )
        ax.axvline(laser_wl, color="red", linestyle=":", linewidth=1.0)
        ax.set_title(f"d/Λ = {grating_aspect:.2f}", fontsize=10)
        ax.set_xlim(1 / (fcen + (df * 0.8) / 2), 1 / (fcen - (df * 0.8) / 2))
        ax.set_ylim(0.01, 0.045)

    for ax in axes[1]:
        ax.set_xlabel("Wavelength (µm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Absorbance")

    axes[0, 0].legend(fontsize=6.5, ncol=2)
    plt.tight_layout()
    plt.savefig("figures/sine_grating_paramscan.png", dpi=150)
    plt.show()


plot_paramscan(absorbance, absorbance_flat, wavelengths, grating_aspects, grating_periods)
