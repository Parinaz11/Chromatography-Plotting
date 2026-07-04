import numpy as np
from scipy.interpolate import CubicSpline, UnivariateSpline
from scipy.ndimage import gaussian_filter1d

def curve_edges(x, y, method='spline', smoothing=0.5, num_points=None):
    """
    Curves the sharp edges of a plot by smoothing transitions between points.
    
    Parameters:
    -----------
    x : array-like
        X-coordinates of the data points
    y : array-like
        Y-coordinates of the data points
    method : str
        Smoothing method to use:
        - 'spline': Cubic spline interpolation (preserves all points)
        - 'smooth_spline': Smoothing spline (may deviate from points)
        - 'gaussian': Gaussian filtering (simple smoothing)
        - 'bezier': Bezier curve approximation (smoothest curves)
    smoothing : float
        Controls the degree of smoothing:
        - For 'smooth_spline': Higher values = more smoothing (0 = interpolation)
        - For 'gaussian': Sigma value for Gaussian kernel (higher = more smoothing)
        - For 'bezier': Tension parameter (0-1, higher = tighter curves)
    num_points : int, optional
        Number of points in the output curve (default: 10x input points)
    
    Returns:
    --------
    x_smooth, y_smooth : arrays of smoothed curve coordinates
    """
    
    x = np.asarray(x)
    y = np.asarray(y)
    sort_idx = np.argsort(x)
    x, y = x[sort_idx], y[sort_idx]
    
    if num_points is None:
        num_points = len(x) * 10
    
    if method == 'spline':
        # Cubic spline interpolation - curves edges while passing through all original points
        cs = CubicSpline(x, y, bc_type='natural')
        x_smooth = np.linspace(x.min(), x.max(), num_points)
        y_smooth = cs(x_smooth)
        
    elif method == 'smooth_spline':
        # Smoothing spline - allows deviation from points for smoother curves
        spline = UnivariateSpline(x, y, s=smoothing * len(x))
        x_smooth = np.linspace(x.min(), x.max(), num_points)
        y_smooth = spline(x_smooth)
        
    elif method == 'gaussian':
        # Gaussian smoothing - simple but effective
        x_smooth = np.linspace(x.min(), x.max(), num_points)
        y_interp = np.interp(x_smooth, x, y)
        y_smooth = gaussian_filter1d(y_interp, sigma=smoothing)
        
    elif method == 'bezier':
        # Bezier curve approximation for very smooth curves
        x_smooth = np.linspace(x.min(), x.max(), num_points)
        y_smooth = bezier_smooth(x, y, x_smooth, tension=smoothing)
        
    else:
        raise ValueError("Method must be 'spline', 'smooth_spline', 'gaussian', or 'bezier'")
    
    return x_smooth, y_smooth


def bezier_smooth(x, y, x_new, tension=0.5):
    """
    Helper function for Bezier curve smoothing.
    """
    y_new = np.zeros_like(x_new)
    
    for i in range(len(x) - 1):
        mask = (x_new >= x[i]) & (x_new <= x[i+1])
        if not np.any(mask):
            continue
            
        if i == 0:
            cp1_y = y[i] + (y[i+1] - y[i]) * tension
        else:
            cp1_y = y[i] + (y[i+1] - y[i-1]) * tension * 0.25
            
        if i == len(x) - 2:
            cp2_y = y[i+1] - (y[i+1] - y[i]) * tension
        else:
            cp2_y = y[i+1] - (y[i+2] - y[i]) * tension * 0.25
        
        t = (x_new[mask] - x[i]) / (x[i+1] - x[i])
        
        y_new[mask] = (1-t)**3 * y[i] + \
                      3*(1-t)**2*t * cp1_y + \
                      3*(1-t)*t**2 * cp2_y + \
                      t**3 * y[i+1]
    
    return y_new


def curve_edges_preserve_peaks(x, y, peak_indices=None, smoothing=0.5):
    """
    Curves edges while preserving specified peaks/valleys exactly.
    
    Parameters:
    -----------
    x, y : array-like
        Data coordinates
    peak_indices : list, optional
        Indices of points to preserve exactly (no smoothing at these points)
    smoothing : float
        Amount of smoothing for non-peak regions
    
    Returns:
    --------
    x_smooth, y_smooth : arrays of smoothed curve coordinates
    """
    x = np.asarray(x)
    y = np.asarray(y)
    
    if peak_indices is None:
        peak_indices = []
    
    weights = np.ones_like(x)
    weights[peak_indices] = 0.1
    
    spline = UnivariateSpline(x, y, w=weights, s=smoothing * len(x))
    x_smooth = np.linspace(x.min(), x.max(), len(x) * 10)
    y_smooth = spline(x_smooth)
    
    return x_smooth, y_smooth


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    # sample data with sharp edges
    x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    y = np.array([1, 3, 2, 5, 4, 7, 3, 8, 6, 9])
    
    x_spline, y_spline = curve_edges(x, y, method='spline')
    x_smooth, y_smooth = curve_edges(x, y, method='smooth_spline', smoothing=0.8)
    x_gauss, y_gauss = curve_edges(x, y, method='gaussian', smoothing=1.5)
    x_bezier, y_bezier = curve_edges(x, y, method='bezier', smoothing=0.3)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    axes[0, 0].plot(x, y, 'ro-', label='Original', markersize=8)
    axes[0, 0].plot(x_spline, y_spline, 'b-', label='Cubic Spline')
    axes[0, 0].set_title('Cubic Spline (Preserves All Points)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(x, y, 'ro-', label='Original', markersize=8)
    axes[0, 1].plot(x_smooth, y_smooth, 'g-', label='Smoothing Spline')
    axes[0, 1].set_title('Smoothing Spline (Controlled Deviation)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(x, y, 'ro-', label='Original', markersize=8)
    axes[1, 0].plot(x_gauss, y_gauss, 'm-', label='Gaussian Smoothing')
    axes[1, 0].set_title('Gaussian Filtering (Simple Smoothing)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(x, y, 'ro-', label='Original', markersize=8)
    axes[1, 1].plot(x_bezier, y_bezier, 'c-', label='Bezier Curves')
    axes[1, 1].set_title('Bezier Curve Smoothing (Maximum Smoothness)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()