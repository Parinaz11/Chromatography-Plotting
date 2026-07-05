# Publication-Quality Analytical Chromatography Plotting

This repository contains a collection of Python scripts for procedurally generating high-quality scientific plots from raw analytical data. The project focuses on recreating highly stylized reference figures by combining Bezier curve smoothing, synthetic chemical noise generation, and baseline drift simulation.


## Features

- **Bezier Curve Smoothing:**
  Converts discrete analytical data into smooth, natural-looking curves using Bezier interpolation.

- **Procedural Signal & Noise Generation:**
Simulates realistic chemical "grass" noise with highly configurable parameters, including multi-segment variance and randomized fluctuations.

- **Synthetic Baseline Drift:**
  Generates realistic baseline variations commonly observed in GC and GC-MS chromatograms.

- **High-Precision Peak Tracking:**
  Detects local minima and accurately handles overlapping peaks for more faithful signal reconstruction.

- **Publication-Ready Styling:**
  Automatically applies consistent Matplotlib styling, including:
    - Major and minor ticks
    - Customized axis formatting
    - Bounding boxes
    - High-resolution (300 DPI) figure export

---

# Repository Structure

## 0. Curve Smoothing Utilities (`curving_methods.py` in 1_PE_PP_PS_PET)

This module contains reusable utilities for smoothing and analyzing curves using several interpolation techniques, including:

- Cubic Spline Interpolation
- Smoothing Splines
- Gaussian Filtering
- Bezier Curve Approximation
- Peak-preserving smoothing

These utilities were developed to experiment with different curve reconstruction methods before generating the final publication-quality figures using Bezier Curve.

<p align="center">
  <img src="./1_PE_PP_PS_PET/curves.png" width="700">
</p>

## 1. Polymer Spectra (`1_PE_PP_PS_PET`)

This module generates smooth analytical spectra for various polymers including:

- Polyethylene (PE)
- Polypropylene (PP)
- Polystyrene (PS)
- Polyethylene Terephthalate (PET)

The scripts transform raw spectral data into visually polished curves using Bezier smoothing and controlled procedural noise, closely reproducing reference plots.

### Sample Image

<p align="center">
  <img src="./1_PE_PP_PS_PET/SamplePlot.jpg" width="450">
</p>

### Generated Output

<p align="center">
  <img src="./1_PE_PP_PS_PET/Plots_14_Line0.7_850&0.35_1000&0.2_900&0.7_700&0.5/FTIR_PE-06.png" width="700">
</p>

---

## 2. Total Ion Chromatograms (`2_GC_GCMS_TIC_chromatogram`)

This module provides a complete procedural chromatogram generation pipeline for both **Gas Chromatography (GC)** and **Gas Chromatography–Mass Spectrometry (GC-MS)**.

The generated chromatograms combine:

- Original peak data
- Exponential peak tailing
- Synthetic baseline drift
- Procedural chemical noise
- Consistent scientific formatting


### GC-MS (`1_GCMS`)

Generates realistic GC-MS chromatograms with:

- Accurate retention time (RT) tracking
- Complex overlapping peaks
- Synthetic baseline modeling
- Publication-quality visualization

#### Example Output

<p align="center">
  <img src="./2_GC_GCMS_TIC_chromatogram/1_GCMS/GCMS_PE_Chromatogram.png" width="700">
</p>


### Standard GC (`2_GC`)

Generates standard GC chromatograms while maintaining the same styling and procedural noise model, adapted for PE and PET datasets.

#### Example Output

<p align="center">
  <img src="./2_GC_GCMS_TIC_chromatogram/2_GC/GC_TIC_Chromatogram_PE05.png" width="700">
</p>

---

# Installation and Usage

Clone the repository:

```bash
git clone https://github.com/Parinaz11/Procedural-Chromatography-Plotting.git
```

Install the required dependencies:

```bash
pip install numpy pandas matplotlib
```

Navigate to the desired project directory and execute the corresponding Python script.

Example:

```bash
cd 2_GC_GCMS_TIC_chromatogram/1_GCMS
python GCMS_PS03.py
```

The scripts automatically:

- Generate the required output directory (e.g., `Plots_16`)
- Save publication-quality figures
- Export PNG images at **300 DPI**


# Dependencies

- Python 3.x
- NumPy
- Pandas
- Matplotlib

Install them with:

```bash
pip install numpy pandas matplotlib
```
