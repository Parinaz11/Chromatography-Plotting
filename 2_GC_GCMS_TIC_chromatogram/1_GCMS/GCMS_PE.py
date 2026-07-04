import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import io
import os

# ==========================================
# DATA
# ==========================================
csv_data = """Peak,RT,Height,Width,Tailing
1,3.8,19296,0.09,0.03
2,4.3,35265,0.09,0.03
3,4.9,34275,0.09,0.03
4,5.5,58345,0.1,0.03
5,6,76062,0.1,0.03
6,6.5,56931,0.1,0.03
7,7,86307,0.1,0.04
8,7.5,50649,0.1,0.06
9,8.1,68996,0.11,0.04
10,8.7,77599,0.11,0.04
11,9.3,122235,0.11,0.05
12,9.9,78487,0.12,0.05
13,10.5,173891,0.12,0.05
14,11.1,141989,0.12,0.05
15,11.7,166346,0.13,0.05
16,12.3,131125,0.13,0.05
17,12.9,166311,0.13,0.06
18,13.5,214543,0.13,0.06
19,14.1,235452,0.14,0.04
20,14.7,230943,0.14,0.06
21,15.2,262173,0.15,0.07
22,15.8,168238,0.15,0.07
23,16.4,261765,0.16,0.07
24,16.9,230029,0.16,0.07
25,17.6,407811,0.17,0.08
26,18.1,222356,0.17,0.08
27,18.8,596486,0.18,0.08
28,19.4,303238,0.18,0.08
29,20,459095,0.19,0.09
30,20.6,262573,0.19,0.09
31,21.2,770061,0.2,0.1
32,21.8,472299,0.2,0.1
33,22.4,717223,0.21,0.12
34,22.9,585000,0.21,0.1
35,23.6,818234,0.22,0.11
36,24.1,742050,0.22,0.11
37,24.8,950337,0.23,0.11
38,25.3,727228,0.23,0.11
39,26.1,1209388,0.24,0.12
40,26.7,765202,0.24,0.12
41,27.4,1055829,0.25,0.12
42,28,740823,0.25,0.1
43,28.7,1148066,0.26,0.13
44,29.4,779959,0.26,0.13
45,30.2,894357,0.27,0.13
46,31.0,620657,0.28,0.14
47,31.8,644342,0.29,0.14
48,32.7,699028,0.3,0.14
49,33.6,653305,0.31,0.15
50,34.5,422765,0.32,0.15
51,35.5,311213,0.34,0.15
52,36.6,421588,0.35,0.16
53,37.8,301262,0.36,0.16
54,39,352116,0.38,0.16
55,40.3,227123,0.4,0.19
56,41.8,171985,0.42,0.17
57,43.5,128874,0.44,0.17
58,45.3,132559,0.46,0.18
59,47.4,77926,0.48,0.18
60,49.8,83889,0.5,0.18"""

# ==========================================
# SIGNAL GENERATION
# ==========================================
def generate_chromatogram():
    df_main = pd.read_csv(io.StringIO(csv_data))
    np.random.seed(2026) 
    
    t_max = 65.0
    
    peaks_data = []  
    for _, row in df_main.iterrows():
        rt = row['RT']
        h = row['Height']
        
        peaks_data.append((rt, h))
        
        num_left = np.random.randint(3, 6) 
        left_step = np.random.uniform(0.025, 0.035)
        current_h_left = h
        for i in range(1, num_left + 1):
            offset = i * left_step
            current_h_left *= np.random.uniform(0.35, 0.75)
            peaks_data.append((rt - offset, current_h_left))
            
        num_right = np.random.randint(3, 6) 
        right_step = np.random.uniform(0.025, 0.035)
        current_h_right = h
        for i in range(1, num_right + 1):
            offset = i * right_step
            current_h_right *= np.random.uniform(0.35, 0.75)
            peaks_data.append((rt + offset, current_h_right))
            
    critical_rts = [p[0] for p in peaks_data]

    num_segments = 80
    t_edges = np.linspace(0, t_max, num_segments + 1)
    
    time_list = []
    noise_list = []
    
    for i in range(num_segments):
        t_start = t_edges[i]
        t_end = t_edges[i+1]
        
        dt_seg = np.random.uniform(0.015, 0.075) 
        
        t_seg = np.arange(t_start, t_end, dt_seg)
        if len(t_seg) == 0:
            t_seg = np.array([t_start])
            
        var_seg = np.random.uniform(0.05, 0.23) 
        noise_seg = np.random.normal(0, var_seg, len(t_seg))
        
        time_list.append(t_seg)
        noise_list.append(noise_seg)
        
    time_base = np.concatenate(time_list)
    noise_base = np.concatenate(noise_list)

    time_full = np.concatenate([time_base, critical_rts])
    time_full = np.unique(time_full)  
    time_full.sort()
    time = time_full
    
    noise = np.interp(time, time_base, noise_base)

    def add_sharp_stick(t_array, center, height, sigma=0.007):
        return height * np.exp(-((t_array - center) / sigma)**2)

    peak_signal = np.zeros_like(time)
    for center, height in peaks_data:
        peak_signal = np.maximum(peak_signal, add_sharp_stick(time, center, height, sigma=0.007))

    max_peak = np.max(peak_signal)
    if max_peak > 0:
        peak_signal = (peak_signal / max_peak) * 100.0

    baseline_trend = 0.4 + 1.8 * (time / t_max)
    baseline_hump = 1.0 * np.exp(-((time - 16.2) / 4.5)**2)
    combined_baseline = baseline_trend + baseline_hump
    
    final_signal = peak_signal + combined_baseline + noise
    final_signal = np.clip(final_signal, 0, None)
    
    return time, final_signal, df_main

# ==========================================
# PLOTTING & STYLING
# ==========================================
def plot_chromatogram():
    output_dir = "Plots_15"
    os.makedirs(output_dir, exist_ok=True)
    out_png = "GCMS_PE_Chromatogram.png"
    
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
    plt.rcParams['font.size'] = 10

    time, final_signal, df_main = generate_chromatogram()

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300) 
    
    ax.plot(time, final_signal, color="#1A1A1A", linewidth=0.7, zorder=3)

    ax.set_xlabel('Time (min)', fontsize=11, labelpad=8)
    ax.set_ylabel('Relative Abundance (%)', fontsize=11, labelpad=8)
    ax.set_xlim(0, 65)
    ax.set_ylim(0, 104)

    ax.set_title(r'GC-MS TIC Chromatogram | PE (98% Yield)', fontsize=14, fontweight='bold', pad=15)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color('black')

    ax.tick_params(direction='in', which='major', length=5, width=1.0, top=True, right=True)
    ax.tick_params(direction='in', which='minor', length=3, width=0.8, top=True, right=True)
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_minor_locator(MultipleLocator(1))

    ax.text(0.01, 0.96, f"RT: 0.00 - {time.max():.2f}", transform=ax.transAxes, 
            fontsize=10, va='top', ha='left')

    plt.tight_layout()
    combined_path = os.path.join(output_dir, out_png)
    plt.savefig(combined_path, dpi=300)
    print(f"Success! Chromatogram generated and saved to: {combined_path}")

if __name__ == "__main__":
    plot_chromatogram()

