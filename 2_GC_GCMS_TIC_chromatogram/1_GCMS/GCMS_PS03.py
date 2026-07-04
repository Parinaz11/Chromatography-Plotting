# GC-MS TIC Chromatogram

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, AutoMinorLocator
import io
import os

# ==========================================
# DATA
# ==========================================
csv_data = """Peak,RT (min),Height_CPS,Width,Tailing,Baseline_Noise
1,3.566,123734,0.065,0.039,354
2,3.985,119036,0.073,0.028,371
3,4.686,118823,0.06,0.033,353
4,5.247,124721,0.065,0.031,317
5,5.703,120601,0.065,0.031,325
6,6.614,116901,0.072,0.063,408
7,7.263,118474,0.068,0.067,418
8,7.969,151000,0.083,0.045,311
9,8.511,128655,0.079,0.074,327
10,9.288,146500,0.075,0.076,341
11,9.969,136364,0.08,0.073,338
12,10.902,138066,0.091,0.064,452
13,11.535,147436,0.097,0.084,462
14,12.377,161402,0.107,0.072,409
15,12.986,166672,0.114,0.091,448
16,13.735,187716,0.102,0.087,389
17,14.613,204462,0.097,0.107,447
18,15.295,230181,0.092,0.083,457
19,16.279,272287,0.11,0.113,466
20,17.032,302979,0.107,0.103,510
21,17.862,374914,0.112,0.093,418
22,18.565,412929,0.113,0.101,436
23,19.513,498775,0.12,0.112,464
24,20.094,561231,0.129,0.125,477
25,20.667,617468,0.126,0.111,591
26,20.927,649125,0.125,0.116,505
27,21.392,680448,0.121,0.131,513
28,21.691,704073,0.118,0.15,565
29,22.117,758622,0.127,0.157,505
30,22.644,770051,0.131,0.157,527
31,23.059,820048,0.144,0.167,489
32,23.512,870631,0.136,0.175,502
33,23.758,906376,0.142,0.153,553
34,24.169,1085000,0.134,0.185,470
35,24.593,992348,0.132,0.181,478
36,24.925,1042849,0.134,0.175,495
37,25.311,1286946,0.137,0.193,516
38,25.794,1118823,0.156,0.195,470
39,26.134,1189020,0.139,0.185,523
40,26.641,1312276,0.151,0.193,597
41,26.985,1205048,0.142,0.188,736
42,27.48,1196508,0.155,0.205,491
43,27.848,1429970,0.153,0.193,522
44,28.155,1296962,0.151,0.222,671
45,28.68,1191855,0.153,0.201,653
46,29.073,1474236,0.151,0.216,591
47,29.373,1279348,0.159,0.206,601
48,29.749,1238823,0.155,0.216,621
49,30.244,1354506,0.152,0.232,549
50,30.514,1253395,0.153,0.241,590
51,30.928,1215181,0.163,0.229,727
52,31.382,1298000,0.173,0.234,628
53,32.069,1048834,0.167,0.235,541
54,32.64,1038107,0.167,0.248,669
55,33.249,906986,0.172,0.265,595
56,33.867,814775,0.18,0.26,765
57,34.39,742000,0.176,0.274,661
58,35.016,717384,0.174,0.277,616
59,35.514,682695,0.185,0.264,621
60,36.107,605396,0.183,0.293,625"""

# ==========================================
# SIGNAL GENERATION ENGINE
# ==========================================
def generate_chromatogram():
    df_main = pd.read_csv(io.StringIO(csv_data))
    np.random.seed(2026)  # reproducible
    
    t_max = 65.0
    time = np.linspace(0, t_max, 100000)
    
    explicit_overlaps = [
        (24.260, 1080000), (24.531, 1050000), (24.996, 1100000),
        (28.196, 1300000), (28.506, 1400000), (28.512, 1450000),
        (30.608, 1250000), (31.075, 1210000), (31.280, 1280000)
    ]
    
    all_main_peaks = list(zip(df_main['RT (min)'], df_main['Height_CPS'])) + explicit_overlaps
    all_main_peaks.sort(key=lambda x: x[0])
    
    peaks_data = []  
    
    for rt, h in all_main_peaks:
        sigma_base = 0.007
        
        if 24.0 <= rt <= 32.0:
            sigma_base = 0.009
            
        peaks_data.append((rt, h, sigma_base))
        
        num_left = np.random.randint(3, 6) 
        left_step = np.random.uniform(0.025, 0.035)
        current_h_left = h
        for i in range(1, num_left + 1):
            offset = i * left_step
            current_h_left *= np.random.uniform(0.35, 0.75)
            peaks_data.append((rt - offset, current_h_left, sigma_base))
            
        if 28.0 <= rt <= 31.0:
            num_right = np.random.randint(6, 12) 
            right_decay_min, right_decay_max = 0.65, 0.85 
        else:
            num_right = np.random.randint(3, 6) 
            right_decay_min, right_decay_max = 0.35, 0.75
            
        right_step = np.random.uniform(0.025, 0.035)
        current_h_right = h
        for i in range(1, num_right + 1):
            offset = i * right_step
            current_h_right *= np.random.uniform(right_decay_min, right_decay_max)
            peaks_data.append((rt + offset, current_h_right, sigma_base))

    for _ in range(8):
        rt_res = np.random.uniform(36.5, 45.0)
        h_res = np.random.uniform(20000, 80000)
        peaks_data.append((rt_res, h_res, 0.007))

        for i in range(1, 3):
            peaks_data.append((rt_res + i*0.03, h_res * (0.5**i), 0.007))

    def add_sharp_stick(t_array, center, height, sigma):
        return height * np.exp(-((t_array - center) / sigma)**2)

    peak_signal = np.zeros_like(time)
    for center, height, sig in peaks_data:
        peak_signal = np.maximum(peak_signal, add_sharp_stick(time, center, height, sigma=sig))

    # baseline "Grass" Generation (Chemical Noise)
    num_grass = 4000
    grass_rts = np.random.uniform(1.0, 65.0, num_grass) # 55.0
    grass_heights = np.random.exponential(scale=10000, size=num_grass) # 15000 
    
    grass_signal = np.zeros_like(time)
    for grt, gh in zip(grass_rts, grass_heights):
        grass_signal += gh * np.exp(-((time - grt) / 0.015)**2)

    baseline_drift = 2000 + 100 * time + 3000 * np.exp((time - 35) / 10.0)

    final_signal = peak_signal + grass_signal + baseline_drift
    
    max_peak = np.max(final_signal)
    if max_peak > 0:
        final_signal = (final_signal / max_peak) * 100.0

    return time, final_signal

# ==========================================
# PLOTTING & STYLING
# ==========================================
def plot_chromatogram():
    output_dir = "Plots_16"
    os.makedirs(output_dir, exist_ok=True)
    out_png = "GCMS_PS03_Final.png"
    
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']

    time, final_signal = generate_chromatogram()

    fig, ax = plt.subplots(figsize=(12, 6), dpi=300) 
    
    ax.plot(time, final_signal, color="black", linewidth=0.6, zorder=3)

    ax.set_xlabel('Retention Time (min)', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_ylabel('Relative Abundance (%)', fontsize=12, fontweight='bold', labelpad=10)
    
    ax.set_xlim(0, 65)
    ax.set_ylim(-1, 105) 

    ax.set_title('GC-MS TIC Chromatogram | PS-03 (Polystyrene + Amorphous Silica, 74.6% Yield)', fontsize=14, fontweight='bold', pad=15)

    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
        spine.set_color('black')

    ax.tick_params(direction='in', which='major', length=6, width=1.2, top=True, right=True, labelsize=10)
    ax.tick_params(direction='in', which='minor', length=3, width=0.8, top=True, right=True)
    
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))

    plt.tight_layout()
    combined_path = os.path.join(output_dir, out_png)
    plt.savefig(combined_path, dpi=300, bbox_inches='tight')
    print(f"Success! Final chromatogram saved to: {combined_path}")

if __name__ == "__main__":
    plot_chromatogram()




