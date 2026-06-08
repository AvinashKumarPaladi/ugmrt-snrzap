#!/usr/bin/env python3
"""
SNR-based channel zapper for uGMRT pulsar FITS archives.

Author : Avinash Kumar Paladi <avinashkumarpaladi@gmail.com>

Computes a per-channel S/N using one of three methods, flags channels
below a threshold, optionally saves a zapped archive via `paz`, and
logs all output to stdout (redirect with `>`).

Usage:
    python3 snrzap.py <FITS-files>... [options] > <psrname>.zaplog.factor<f>.log

Options:
    --factor FACTOR          Sigma-clipping factor f  (default: 1.0)
                             Cutoff = mean(SNR) - f * std(SNR)
    --snr-threshold VALUE    Use a fixed SNR cutoff instead of sigma-clipping
    --method METHOD          SNR method: Max | Weq | medianWeq  (default: Weq)
    --save                   Write the zapped archive and SNR plot to disk
    --output OUTPUT          Output FITS filename (default: <input>.snrzap.fits)

Examples:
    python3 snrzap.py obs.fits --factor 1.5 --save > J0437.zaplog.factor1.5.log
    python3 snrzap.py obs.fits --snr-threshold 10 --method Max --save
    python3 snrzap.py obs.fits --factor 2 --method medianWeq --save
"""

__author__ = "Avinash Kumar Paladi"
__email__  = "avinashkumarpaladi@gmail.com"

import argparse
import os
import sys
import time

import numpy as np
from numpy import fft
from scipy import optimize as opt

import matplotlib
matplotlib.use('Agg')   # non-interactive; change to TkAgg/Qt5Agg for pop-up windows
import matplotlib.pyplot as plt

try:
    import psrchive
except ImportError:
    sys.exit("ERROR: psrchive Python bindings not found. "
             "Install PSRCHIVE with Python bindings and try again.")


# ---------------------------------------------------------------------------
# Settings (mirroring pplib.py defaults)
# ---------------------------------------------------------------------------

F0_fact = 0   # ignore DC component in Fourier fit


# ---------------------------------------------------------------------------
# uGMRT band helper
# ---------------------------------------------------------------------------

def get_gmrt_band(arch):
    """
    Determines the uGMRT band (2, 3, 4, or 5) for a PSRCHIVE archive
    observed with GMRT, based on the central frequency.

    uGMRT Band Ranges:
        Band 2: 120  - 250  MHz
        Band 3: 250  - 500  MHz
        Band 4: 550  - 850  MHz
        Band 5: 1000 - 1460 MHz

    Parameters
    ----------
    arch : psrchive.Archive
        Loaded PSRCHIVE archive object.

    Returns
    -------
    x : int or None
        Band number (2, 3, 4, or 5), or None if telescope is not GMRT
        or frequency does not match any known band.
    """
    telescope = arch.get_telescope().strip().upper()
    if telescope not in ("GMRT", "UGMRT"):
        print(f"Telescope is '{telescope}', not GMRT. Returning None.")
        return None

    centre_freq = arch.get_centre_frequency()

    GMRT_BANDS = {
        2: (120,  250),
        3: (250,  500),
        4: (550,  850),
        5: (1000, 1460),
    }

    x = None
    for band, (f_low, f_high) in GMRT_BANDS.items():
        if f_low <= centre_freq <= f_high:
            x = band
            break

    if x is None:
        print(f"Warning: Central frequency {centre_freq:.2f} MHz does not "
              f"fall within any known uGMRT band.")
    return x


# ---------------------------------------------------------------------------
# Noise estimation
# ---------------------------------------------------------------------------

def get_noise_PS(data, frac=4, chans=True):
    """
    Estimate the off-pulse noise via the power spectrum.

    Computes the mean of the highest 1/frac harmonics in the power
    spectrum of each channel (chans=True) or the whole data array.

    Parameters
    ----------
    data  : np.ndarray  (nchan x nbin) or (nbin,)
    frac  : int         inverse fraction of power spectrum to examine
    chans : bool        if True, return per-channel noise array

    Returns
    -------
    noise : np.ndarray (nchan,) or float
    """
    if chans:
        noise = np.zeros(len(data))
        for ichan in range(len(noise)):
            prof = data[ichan]
            FFT  = fft.rfft(prof)
            pows = np.real(FFT * np.conj(FFT)) / len(prof)
            kc   = int((1 - frac**-1) * len(pows))
            noise[ichan] = np.sqrt(np.mean(pows[kc:]))
        return noise
    else:
        raveld = data.ravel()
        FFT    = fft.rfft(raveld)
        pows   = np.real(FFT * np.conj(FFT)) / len(raveld)
        kc     = int((1 - frac**-1) * len(pows))
        return np.sqrt(np.mean(pows[kc:]))


def get_noise(data, method='PS', **kwargs):
    if method == 'PS':
        return get_noise_PS(data, **kwargs, chans=False)
    else:
        raise NotImplementedError(f"Method '{method}' not implemented here.")


# ---------------------------------------------------------------------------
# Phase-shift fitting (FFTFIT, used by normalize_portrait method='prof')
# ---------------------------------------------------------------------------

def fit_phase_shift_function(phase, model=None, data=None, err=None):
    harmind = np.arange(len(model))
    phasor  = np.exp(harmind * 2.0j * np.pi * phase)
    C = -np.real((data * np.conj(model) * phasor).sum()) / err**2.0
    return C


def fit_phase_shift_function_2deriv(phase, model=None, data=None, err=None):
    harmind = np.arange(len(model))
    phasor  = np.exp(harmind * 2.0j * np.pi * phase)
    d2C = -np.real(
        (-4.0 * (np.pi**2.0) * (harmind**2.0) * data * np.conj(model) * phasor).sum()
    ) / err**2.0
    return d2C


def fit_phase_shift(data, model, noise=None, bounds=(-0.5, 0.5), Ns=100):
    """Simple FFTFIT: fit a phase shift between data and model."""
    dFFT      = fft.rfft(data);  dFFT[0] *= F0_fact
    mFFT      = fft.rfft(model); mFFT[0] *= F0_fact
    err       = (get_noise(data) if noise is None else noise) * np.sqrt(len(data) / 2.0)
    p         = np.real(np.sum(mFFT * np.conj(mFFT))) / err**2.0
    other_args = (mFFT, dFFT, err)
    t0        = time.time()
    results   = opt.brute(fit_phase_shift_function, [tuple(bounds)],
                          args=other_args, Ns=Ns, full_output=True)
    duration  = time.time() - t0
    phase_val = results[0][0]
    fmin      = results[1]
    scale     = -fmin / p
    phase_err = (scale * fit_phase_shift_function_2deriv(phase_val, mFFT, dFFT, err))**-0.5
    scale_err = p**-0.5
    red_chi2  = (np.real(np.sum(dFFT * np.conj(dFFT))) / err**2.0
                 - (fmin**2 / p)) / (len(data) - 2)
    snr       = (scale**2 * p)**0.5

    class Result:
        pass
    r = Result()
    r.phase = phase_val; r.phase_err = phase_err
    r.scale = scale;     r.scale_err = scale_err
    r.snr = snr;         r.red_chi2 = red_chi2
    r.duration = duration
    return r


# ---------------------------------------------------------------------------
# Portrait normalisation
# ---------------------------------------------------------------------------

def normalize_portrait(port, method='rms', weights=None, return_norms=False):
    """
    Normalize each profile in the portrait (nchan x nbin).

    method = 'prof' : scale each channel so its amplitude matches the
                      weighted mean profile (via FFTFIT).
    """
    if method not in ("mean", "max", "prof", "rms", "abs"):
        raise ValueError(f"Unknown normalization method: '{method}'")

    norm_port = np.zeros(port.shape)
    norm_vals = np.ones(len(port))

    if method == "prof":
        good_ichans = np.where(port.sum(axis=1) != 0.0)[0]
        w           = np.ones(len(good_ichans)) if weights is None else weights[good_ichans]
        mean_prof   = np.average(port[good_ichans], axis=0, weights=w)

    for ichan in range(len(port)):
        if port[ichan].any():
            if method == "mean":
                norm = port[ichan].mean()
            elif method == "max":
                norm = port[ichan].max()
            elif method == "prof":
                norm = fit_phase_shift(port[ichan], mean_prof).scale
            elif method == "rms":
                norm = get_noise(port[ichan])
            else:                         # 'abs'
                norm = (port[ichan]**2.0).sum()**0.5
            norm_port[ichan] = port[ichan] / norm
            norm_vals[ichan] = norm

    return (norm_port, norm_vals) if return_norms else norm_port


def normalize_per_channel_prof(portrait, weights=None, return_norms=False):
    """
    Normalize each channel profile so that its scale factor relative to
    the weighted mean profile equals 1  (method='prof').
    """
    portrait = np.asarray(portrait, dtype=float)
    return normalize_portrait(portrait, method='prof',
                              weights=weights, return_norms=return_norms)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_norm(arch, badchans, method="prof", outbase=""):
    """Side-by-side normalised portrait before and after zeroing bad channels.
    Always saves the plot to disk as <outbase>.norm.png."""
    arch.dedisperse()
    arch.remove_baseline()
    data_temp = arch.get_data()[0, 0, :, :]
    data      = normalize_portrait(data_temp, method=method,
                                   weights=None, return_norms=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    im1 = axes[0].imshow(data, aspect='auto', cmap='hot', origin='lower')
    axes[0].set_title(
        f"Normalised — {arch.get_centre_frequency():.0f} MHz "
        f"{arch.get_bandwidth():.0f} MHz",
        fontsize=13,
    )
    axes[0].set_xlabel("Phase Bins")
    axes[0].set_ylabel("Frequency Channels")
    plt.colorbar(im1, ax=axes[0], label="Intensity")

    data[list(badchans), :] = 0
    im2 = axes[1].imshow(data, aspect='auto', cmap='hot', origin='lower')
    axes[1].set_title(
        f"After zapping bad channels — {arch.get_centre_frequency():.0f} MHz "
        f"{arch.get_bandwidth():.0f} MHz",
        fontsize=13,
    )
    axes[1].set_xlabel("Phase Bins")
    axes[1].set_ylabel("Frequency Channels")
    plt.colorbar(im2, ax=axes[1], label="Intensity")

    fig.suptitle(f"Pulsar: {arch.get_source()}", fontsize=15, fontweight='bold')
    plt.tight_layout()

    norm_plot = f"{outbase}.norm.png"
    plt.savefig(norm_plot, dpi=150)
    plt.close(fig)
    print(f"[plot_norm] Normalised portrait saved -> {norm_plot}")


# ---------------------------------------------------------------------------
# Core SNR zapper
# ---------------------------------------------------------------------------

def snr_zapper(filename, factor=1.0, snr_threshold=None,
               method="Weq", save=False, outfile=None):
    """
    Per-channel S/N zapper.

    Parameters
    ----------
    filename      : str    Input PSRCHIVE FITS archive.
    factor        : float  Sigma-clipping factor f. Cutoff = mu - f*sigma.
    snr_threshold : float  Fixed SNR cutoff (overrides factor if given).
    method        : str    'Max' | 'Weq' | 'medianWeq'
    save          : bool   Write zapped archive and plots to disk.
    outfile       : str    Output filename (default: <input>.snrzap.fits).

    Returns
    -------
    str or None   Path to zapped archive, or None if save=False.
    """
    if not filename:
        return None

    arch = psrchive.Archive_load(filename)
    arch.remove_baseline()
    arch.dedisperse()
    data  = arch.get_data()[0, 0, :, :]
    noise = get_noise_PS(data, frac=4, chans=True)

    # ── Compute per-channel S/N ──────────────────────────────────────────
    if method == "Max":
        peak        = np.max(data, axis=1)
        denominator = noise
        snr = np.divide(peak, denominator,
                        out=np.zeros_like(peak, dtype=float),
                        where=denominator != 0)

    elif method in ("Weq", "medianWeq"):
        data_sum = np.sum(data, axis=1)
        data_sum[data_sum < 0] = 0
        peak = np.max(data, axis=1)
        Weq  = np.divide(data_sum, peak,
                         out=np.zeros_like(data_sum, dtype=float),
                         where=peak != 0)
        if method == "medianWeq":
            Weq = np.median(Weq)
        denominator = noise * np.sqrt(Weq)
        snr = np.divide(data_sum, denominator,
                        out=np.zeros_like(data_sum, dtype=float),
                        where=denominator != 0)
    else:
        sys.exit(f"ERROR: Unknown method '{method}'. "
                 "Choose from: Max, Weq, medianWeq.")

    # ── Determine cutoff ─────────────────────────────────────────────────
    if snr_threshold is not None:
        snrcutoff = snr_threshold
        using_fixed = True
    else:
        mu        = np.mean(snr)
        sigma     = np.std(snr)
        snrcutoff = mu - factor * sigma
        using_fixed = False

    band      = get_gmrt_band(arch)
    bad_chans = np.sort(np.where(snr <= snrcutoff)[0])

    # ── Print summary ────────────────────────────────────────────────────
    print(f"SNR Zapper  |  {__author__} <{__email__}>")
    print(f"  Input     : {filename}")
    print(f"  Method    : {method}")
    print(f"  Band      : {band}")
    if not using_fixed:
        print(f"  mu(SNR)   : {mu:.4f}")
        print(f"  sigma(SNR): {sigma:.4f}")
        print(f"  Factor    : {factor}")
    print(f"  Cutoff    : {snrcutoff:.4f}")
    print(f"  Bad chans : {list(bad_chans)}")
    print(f"  N bad     : {len(bad_chans)}")
    chanstr = ','.join(map(str, bad_chans))
    print(f"  Zap string: {chanstr}")

    # ── SNR plot (always saved) ───────────────────────────────────────────
    outbase = filename.removesuffix('.fits')
    if using_fixed:
        # snr_plot_file = f"{outbase}.snrplot_{method}_cutoff{snrcutoff:.2f}.png"
        snr_plot_file = f"{outbase}.snrplot.png"
        title = rf"Band{band} S/N — method={method} | fixed cutoff $C$={snrcutoff:.2f}"
    else:
        # snr_plot_file = f"{outbase}.snrplot_{method}_factor{factor}.png"
        snr_plot_file = f"{outbase}.snrplot.png"
        title = (rf"Band{band} S/N — method={method} | "
                 rf"cutoff $C = \mu - f\sigma$ = {snrcutoff:.2f}  ($f$={factor})")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(range(len(snr)), snr, 'o-', color='k', ms=4, lw=1)
    if not using_fixed:
        ax.axhline(mu,    color='teal', ls='dashed',
                   label=rf'$\mu_w$ = {mu:.2f}')
        ax.axhline(sigma, color='teal', ls='dashdot',
                   label=rf'$\sigma_w$ = {sigma:.2f}')
    ax.axhline(snrcutoff, color='r', ls='dashed',
               label=rf'Cutoff = {snrcutoff:.2f}')
    ax.scatter(bad_chans, snr[bad_chans], color='r', zorder=5,
               label=f'Zapped ({len(bad_chans)} chans)')
    ax.legend(loc='upper left')
    ax.set_xlabel('Channel', fontweight='bold')
    ax.set_ylabel('S/N',     fontweight='bold')
    ax.set_title(title,      fontweight='bold')
    plt.tight_layout()
    plt.savefig(snr_plot_file, dpi=150)
    plt.close(fig)
    print(f"[snrzap] SNR plot saved -> {snr_plot_file}")

    # ── Normalised portrait plot (always saved) ───────────────────────────
    plot_norm(arch, bad_chans, method="prof", outbase=outbase)

    # ── Save zapped archive (only when --save is set) ─────────────────────
    if save:
        # if outfile is None:
        outfile = f"{outbase}.snrzap.fits"
        cmd = f"paz -z '{chanstr}' -e snrzap.fits {filename}"
        print(f"[snrzap] Running: {cmd}")
        os.system(cmd)
        print(f"[snrzap] Zapped archive -> {outfile}")
        return outfile

    print("[snrzap] Dry run complete. Use --save to write the zapped archive.")
    return None


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        prog="snrzap.py",
        description=(
            "Per-channel S/N zapper for uGMRT pulsar FITS archives.\n"
            "Flags and removes frequency channels below an S/N threshold\n"
            "using one of three weighting methods.\n\n"
            f"Author : {__author__} <{__email__}>"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 snrzap.py obs.fits --factor 1.5 --save"
            " > J0437.zaplog.factor1.5.log\n"
            "  python3 snrzap.py *.fits --snr-threshold 10 --method Max --save\n"
            "  python3 snrzap.py obs.fits --factor 2 --method medianWeq --save\n"
            "  python3 snrzap.py obs.fits --factor 1 --save"
            " --output J0437.Band3.snrzap.fits"
        ),
    )

    parser.add_argument(
        "fits_files",
        nargs="+",
        metavar="FITS-files",
        help="Input PSRCHIVE FITS archive(s).",
    )
    parser.add_argument(
        "--factor",
        type=float,
        default=1.0,
        metavar="FACTOR",
        help=(
            "Sigma-clipping factor f. Cutoff = mean(SNR) - f * std(SNR). "
            "Ignored if --snr-threshold is set. (default: 1.0)"
        ),
    )
    parser.add_argument(
        "--snr-threshold",
        type=float,
        default=None,
        metavar="VALUE",
        help="Fixed SNR cutoff. Overrides --factor if provided.",
    )
    parser.add_argument(
        "--method",
        choices=["Max", "Weq", "medianWeq"],
        default="Weq",
        metavar="METHOD",
        help="SNR computation method: Max | Weq | medianWeq (default: Weq).",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Write the zapped archive to disk (plots are always saved).",
    )
    # parser.add_argument(
    #     "--output",
    #     default=None,
    #     metavar="OUTPUT",
    #     help="Output FITS filename (default: <input>.snrzap.fits).",
    # )

    return parser.parse_args()


def main():
    args = parse_args()

    for f in args.fits_files:
        print(f"Processing: {f}")
        snr_zapper(
            filename      = f,
            factor        = args.factor,
            snr_threshold = args.snr_threshold,
            method        = args.method,
            save          = args.save,
            outfile       = None,
        )
        print()


if __name__ == "__main__":
    main()
