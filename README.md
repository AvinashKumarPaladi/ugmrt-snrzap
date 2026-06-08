# SNR-based Channel Zapper for uGMRT Pulsar Archives

A command-line tool for flagging and removing bad frequency channels from pulsar FITS archives observed with the **uGMRT** (upgraded Giant Metrewave Radio Telescope). Channels are identified by computing a per-channel S/N and clipping those that fall below a threshold.

**Author:** Churchil Dwivedi, Avinash Kumar Paladi  
**Email:** churchil.gw4@gmail.com, avinashkumarpaladi@gmail.com

**Acknowledgments:** These codes were initially written by Churchil Dwivedi and later modified and expanded by Avinash Kumar Paladi.

---

## What it does

1. Loads a PSRCHIVE FITS archive, removes the baseline, and dedisperses it.
2. Estimates the off-pulse noise per channel using a power-spectrum method.
3. Computes a per-channel S/N using one of three methods (`Max`, `Weq`, `medianWeq`).
4. Flags channels below a cutoff — either sigma-clipping (`mu − f × sigma`) or a fixed threshold.
5. **Always** produces two diagnostic plots saved to disk:
   - **`<input>.snrplot.png`** — per-channel S/N with cutoff line and zapped channels highlighted in red.
   - **`<input>.norm.png`** — normalised frequency–phase portrait before and after zapping.
6. Optionally writes a zapped archive to disk using `paz` (requires `--save`).

---

## Requirements

| Dependency | Notes |
|---|---|
| Python ≥ 3.9 | Uses `str.removesuffix` |
| [PSRCHIVE](http://psrchive.sourceforge.net/) | Must be compiled with Python bindings; `paz` must be on `PATH` |
| NumPy | `pip install numpy` |
| SciPy | `pip install scipy` |
| Matplotlib | `pip install matplotlib` |

---

## Installation

```bash
git clone https://github.com/AvinashKumarPaladi/ugmrt-bandshape-equalisation.git
cd ugmrt-bandshape-equalisation
```

No additional installation step is needed — the script runs directly.

---

## Usage

```bash
python3 snrzap.py <FITS-files>... [options] > <psrname>.zaplog.factor<f>.log
```

### Arguments

| Argument | Type | Description |
|---|---|---|
| `FITS-files` | positional (required) | Input PSRCHIVE FITS archive(s) |
| `--factor FACTOR` | optional float | Sigma-clipping factor `f`. Cutoff = `mean(SNR) − f × std(SNR)`. Ignored if `--snr-threshold` is set. (default: `1.0`) |
| `--snr-threshold VALUE` | optional float | Fixed SNR cutoff. Overrides `--factor` if provided. |
| `--method METHOD` | optional str | SNR method: `Max` \| `Weq` \| `medianWeq` (default: `Weq`) |
| `--save` | flag | Write the zapped archive to disk. Plots are **always** saved. |

### Get help

```bash
python3 snrzap.py --help
```

---

## Examples

**Dry run — inspect plots and bad channels without saving the archive:**
```bash
python3 snrzap.py obs.fits --factor 1.5
```

**Save the zapped archive and redirect all output to a log file:**
```bash
python3 snrzap.py obs.fits --factor 1.5 --save > J0437.zaplog.factor1.5.log
```

**Process multiple files with a fixed SNR cutoff using the Max method:**
```bash
python3 snrzap.py *.fits --snr-threshold 10 --method Max --save
```

**Use the medianWeq method with factor 2:**
```bash
python3 snrzap.py obs.fits --factor 2 --method medianWeq --save
```

---

## Output files

For an input file `obs.fits`:

| File | Description | Always written? |
|---|---|---|
| `obs.snrplot.png` | Per-channel S/N plot with cutoff and zapped channels | **Yes** |
| `obs.norm.png` | Normalised portrait before and after zapping | **Yes** |
| `obs.snrzap.fits` | Zapped PSRCHIVE archive (via `paz`) | Only with `--save` |

---

## Example Output

### SNR Plot

![SNR plot showing per-channel signal-to-noise with cutoff and zapped channels](J1939+2134_60083.031278_500.rfiClean.beq.snrplot.png)

*Per-channel S/N for PSR J1939+2134 observed at Band 3. Red points are channels flagged below the cutoff. The dashed red line shows the threshold `C = μ − f·σ`. The teal lines show the mean and standard deviation of the S/N distribution.*

### Normalised Portrait

![Normalised frequency-phase portrait before and after zapping](J1939+2134_60083.031278_500.rfiClean.beq.norm.png)

*Left: normalised frequency–phase portrait before zapping. Right: after zeroing bad channels. The pulse from PSR J1939+2134 is clearly recovered across the full band after removing the flagged channels.*

---

## SNR Methods

### `Weq` (default)
Equivalent-width weighted S/N — the recommended method for most observations.

```
data_sum[ichan]  = sum of profile bins  (negative values clipped to 0)
Weq[ichan]       = data_sum[ichan] / max(profile[ichan])
SNR[ichan]       = data_sum[ichan] / (noise[ichan] × sqrt(Weq[ichan]))
```

### `medianWeq`
Same as `Weq` but uses the **median** `Weq` across all channels instead of the per-channel value. More robust when individual channels have distorted profiles.

### `Max`
Peak-based S/N — simple ratio of the peak amplitude to the off-pulse noise.

```
SNR[ichan] = max(profile[ichan]) / noise[ichan]
```

---

## Cutoff modes

### Sigma-clipping (default)
```
cutoff = mean(SNR) − f × std(SNR)
```
The factor `f` is set with `--factor`. A **larger** `f` is more conservative (fewer channels zapped); a **smaller** `f` is more aggressive.

### Fixed threshold
```
cutoff = VALUE   (set with --snr-threshold)
```
Useful when you know the expected S/N range of your observation or want reproducible results across multiple files.

---

## Noise estimation

Off-pulse noise is estimated via the power spectrum of each channel profile. The mean power of the highest `1/frac` harmonics (default `frac=4`, i.e. the top 25%) is used:

```
noise[ichan] = sqrt( mean( power_spectrum[ichan][kc:] ) )
where  kc = int( (1 − 1/frac) × len(power_spectrum) )
```

---

## uGMRT Band Definitions

| Band | Frequency Range |
|---|---|
| Band 2 | 120 – 250 MHz |
| Band 3 | 250 – 500 MHz |
| Band 4 | 550 – 850 MHz |
| Band 5 | 1000 – 1460 MHz |

A warning is printed if the telescope is not GMRT/uGMRT or the frequency falls outside all known bands.

---

## Notes

- Plots are saved using the non-interactive `Agg` matplotlib backend. To get pop-up windows instead, change `matplotlib.use('Agg')` to `matplotlib.use('TkAgg')` or `matplotlib.use('Qt5Agg')` near the top of the script.
- The zapping is performed by `paz` (part of PSRCHIVE). Ensure `paz` is available on your `PATH`.
- The script processes only the **first sub-integration** and **total intensity** (polarisation 0) for S/N computation.
- Redirect stdout to capture a full log including the bad channel list and `paz` command:
  ```bash
  python3 snrzap.py obs.fits --factor 1 --save > obs.zaplog.log
  ```

---

## License

MIT License. See `LICENSE` for details.

---

## Contact

Churchil Dwivedi — churchil.gw4@gmail.com
Avinash Kumar Paladi — avinashkumarpaladi@gmail.com
