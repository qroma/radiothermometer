# Radiothermometer Modeling

This repository contains exploratory Python models for radiothermometry. The
scripts examine how tissue temperature profiles, microwave radiation,
frequency-dependent attenuation, antenna characteristics, and RF switch
asymmetry can affect the measured signal. The models use simplified example
parameters and are intended for simulation and visualization.

## Scripts

- `radiotermometer.py` models a temperature profile through tissue, estimates
  Rayleigh-Jeans radiation and signal attenuation at 1 GHz, and displays plots
  of temperature, radiation, and signal intensity.
- `radiotermometer with multiple GHz.py` compares signal attenuation with depth
  across frequencies from 1 to 10 GHz using a frequency-dependent absorption
  model.
- `radiotermometer antena.py` adds a localized Gaussian temperature hotspot
  and compares frequency response and example working-depth ranges for several
  antenna types.
- `switch asymmetry adev sim.py` simulates RF channel drift and receiver noise,
  then compares uncompensated and periodically compensated measurements using
  overlapping Allan deviation. It writes a plot, two CSV data files, and a
  text summary to the `switch asymmetry sim output` folder beside the script.
- `rf signal_vs_depth.py` models tissue contributions to a radiometer signal
  across depth and frequency, and generates plots for muscle and fat tissue.
- `adev_simulation.py` simulates switch-channel drift and compares Allan
  deviation before and after periodic software compensation using Monte Carlo
  runs. It saves a comparison plot and a text summary beside the script.
- `adev_simulation_with_interpolation.py` compares uncompensated measurements
  with sample-and-hold and linearly interpolated compensation coefficients.
  It saves comparison plots and a text summary beside the script.
- `adev_simulation_with_avg.py` generates 120 seconds of synthetic samples at
  the 200 Hz Dicke switch frequency for uncompensated, compensated, and linearly
  interpolated compensation cases. It calculates overlapping Allan deviation
  with an O(N) cumulative-sum implementation, converts the results to temperature
  uncertainty, prints the optimal integration time and readiness result, and
  compares the curves against the theoretical white-noise asymptote and allowed
  temperature error.

## Requirements and Running

The scripts use NumPy and Matplotlib. `adev_simulation.py` and
`adev_simulation_with_interpolation.py` also require AllanTools (`allantools`)
and SciPy (`scipy`); `switch asymmetry adev sim.py` also requires AllanTools.
`adev_simulation_with_avg.py` uses a cumulative-sum implementation and does not
require AllanTools or SciPy. Install the required packages in the Python
environment selected for this project in VS Code, then run a script with
**Run Python File**. Some scripts display plots, while others save generated
files beside the script or in the specified output folder.
