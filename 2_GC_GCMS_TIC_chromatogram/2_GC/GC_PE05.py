# PE Data - GC TIC Chromatogram
# Sample: PE-05_Initial (Initial version, ~60% yield)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, AutoMinorLocator
import io
import os

# ==========================================
# 1. DATA 
# ==========================================
csv_data = """Peak	Compound	RT_min	Height_CPS	Width	Tailing	Baseline_Noise	Area_Approx	Area_Percent	Category	Note
1	Air/N2 impurity	0.552	2800	0.018	1.01	54	50	0.04	Impurity	Carrier gas
2	H2O impurity	0.652	1200	0.02	1.02	58	24	0.02	Impurity	Moisture
3	Solvent Front	1.05	4800	0.082	1	64	394	0.01	Solvent	Injection artifact
4	Hydrogen	0.812	8500	0.025	1.02	62	213	0.11	Gas	Trace (thermal cracking)
5	Methane	2.492	452000	0.042	1.01	65	18984	4.91	Gas	-
6	Ethane	3.222	630000	0.043	1.02	76	27090	6	Light HC	Reduced
7	Ethylene	3.782	1600000	0.052	1.03	82	83200	15.5	Light HC	Main olefin
8	Propane	4.542	840000	0.054	1.04	79	45360	8.5	Light HC	Reduced
9	Propylene	5.172	1250000	0.062	1.04	91	77500	12.6	Light HC	Dominant
10	n-Butane	6.052	580000	0.067	1.06	96	38860	6	Light HC	Reduced
11	i-Butane	6.732	390000	0.072	1.05	95	28080	4.2	Light HC	Reduced
12	1,3-Butadiene	7.472	850000	0.075	1.07	108	63750	9.6	Light HC	Increased to realistic level
13	n-Pentane	8.292	168000	0.083	1.08	112	13944	3.7	Aliphatic	Reduced
14	1-Pentene	8.652	188000	0.08	1.09	115	15040	4.2	Olefin	α-olefin increased
15	n-Hexane	9.832	130000	0.092	1.09	126	11960	3.2	Aliphatic	Reduced
16	1-Hexene	10.102	158000	0.088	1.1	130	13904	3.8	Olefin	α-olefin increased
17	Benzene	10.532	28500	0.091	1.13	134	2594	0.65	Aromatic	Trace
18	n-Heptane	11.342	95000	0.102	1.09	143	9690	2.4	Aliphatic	Reduced
19	Toluene	12.072	22500	0.103	1.14	149	2318	0.51	Aromatic	Trace
20	n-Octane	12.852	55000	0.111	1.11	164	6105	1.4	Aliphatic	Reduced
21	1-Octene	13.102	68000	0.108	1.12	168	7344	2.8	Olefin	α-olefin increased
22	C9-C10 fraction	14.502	175000	0.125	1.13	192	21875	4.19	Aliphatic	Grouped
23	C11-C12 fraction	16.202	140000	0.138	1.15	218	19320	3.4	Aliphatic	Grouped
24	C13-C20 wax	18.502	290000	0.155	1.18	245	44950	8.5	Heavy	Wax fraction reduced
25	Unknown heavies	20.102	36000	0.142	1.12	252	5112	0.87	Impurity	Trace
26	Unknown trace	11.85	12000	0.065	1.1	140	780	0.2	Impurity	Trace natural"""

# ==========================================
# 2. DYNAMIC SIGNAL ENGINE
# ==========================================
def generate_chromatogram():
    df_main = pd.read_csv(io.StringIO(csv_data), sep='\t')
    np.random.seed(2026) 
    
    t_max = 22.0
    time = np.linspace(0, t_max, 50000)
    
    all_main_peaks = list(zip(df_main['RT_min'], df_main['Height_CPS']))
    peaks_data = []
    
    for rt, h in all_main_peaks:
        sigma = 0.007 
        peaks_data.append((rt, h, sigma))
        
        # adding neighbors for subtle peak tailing/base widening
        num_left, num_right = 4, 4
        for i in range(1, num_left+1): peaks_data.append((rt - i*0.03, h*(0.5**i), sigma))
        for i in range(1, num_right+1): peaks_data.append((rt + i*0.03, h*(0.7**i), sigma))

    peak_signal = np.zeros_like(time)
    for c, h, s in peaks_data:
        peak_signal = np.maximum(peak_signal, h * np.exp(-((time - c) / s)**2))

    # ==========================================
    # EXPONENTIAL DECAY GRASS GENERATION
    # ==========================================
    num_segments = int(t_max * 2) 
    grass_signal = np.zeros_like(time)
    segment_edges = np.linspace(0, t_max, num_segments + 1)
    
    for i in range(num_segments):
        t_center = (segment_edges[i] + segment_edges[i+1]) / 2.0
        
        decay_factor = np.exp(-3.0 * (t_center / t_max)) 
        
        # noise logic
        segment_noise_scale = 2000 + (15000 * decay_factor)
        
        num_grass_in_seg = int(30 + (300 * decay_factor))
        
        for _ in range(num_grass_in_seg):
            grt = np.random.uniform(segment_edges[i], segment_edges[i+1])
            gh = np.random.exponential(scale=segment_noise_scale)
            gw = np.random.uniform(0.008, 0.015) 
            grass_signal += gh * np.exp(-((time - grt) / gw)**2)

    baseline_drift = 1000 + 15000 * np.exp(-2.5 * (time / t_max))
    
    final_signal = peak_signal + grass_signal + baseline_drift
    
    return time, (final_signal / np.max(final_signal)) * 100.0


# ==========================================
# 3. PLOTTING & STYLING
# ==========================================
def plot_chromatogram():
    output_dir = "Plots_18" 
    os.makedirs(output_dir, exist_ok=True)
    out_png = "GC_TIC_Chromatogram_PE05.png"
    
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']

    time, final_signal = generate_chromatogram()

    fig, ax = plt.subplots(figsize=(12, 6), dpi=300) 
    
    ax.plot(time, final_signal, color="black", linewidth=0.6, zorder=3)

    ax.set_xlabel('Retention Time (min)', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_ylabel('Relative Abundance (%)', fontsize=12, fontweight='bold', labelpad=10)
    
    ax.set_xlim(0, 22)
    ax.set_ylim(-1, 105)

    ax.set_title('GC Chromatogram | PE-05', fontsize=14, fontweight='bold', pad=15)

    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
        spine.set_color('black')

    ax.tick_params(direction='in', which='major', length=6, width=1.2, top=True, right=True, labelsize=10)
    ax.tick_params(direction='in', which='minor', length=3, width=0.8, top=True, right=True)
    
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.xaxis.set_minor_locator(AutoMinorLocator(4))

    plt.tight_layout()
    combined_path = os.path.join(output_dir, out_png)
    plt.savefig(combined_path, dpi=300, bbox_inches='tight')
    print(f"Success! Final chromatogram saved to: {combined_path}")

if __name__ == "__main__":
    plot_chromatogram()


