I need to build a 3D geometry-constrained reaction-diffusion forward model in Python to simulate extracellular serotonin (5-HT) kinetics and deconvolve data from a GRAB-5HT sensor. 

### Data Structure & Experimental Parameters
- **Data:** 4D fluorescent time-series imaging of the C. elegans head. Array shape is (T, Z, Y, X).
- **Temporal Resolution:** ~500 ms per 3D volume.
- **Spatial Resolution:** [Insert your dX, dY, dZ voxel sizes in micrometers here, e.g., 0.3 x 0.3 x 1.0 um].

### Biophysical Constraints & Core Logic
Because 500 ms is too slow to catch free diffusion directly, we CANNOT fit the diffusion coefficient (D) or sensor kinetics from the data. We must fix them using literature values and solve the forward problem to fit spatial release/reuptake parameters.

1. **Diffusion Coefficients (Fixed):**
   - In free fluid (cavities): D_free = 400 um^2/s
   - In tissue (accounting for a tortuosity of ~1.6): D_eff = 150 um^2/s

2. **Sensor Kinetics (Fixed reaction filter):**
   - The observed fluorescence tracks the Bound Sensor state [B], not free serotonin [C].
   - dB/dt = k_on * C * (Total_Sensor - B) - k_off * B
   - Use standard literature constants for GRAB-5HT: [Insert your sensor Kd / k_off if known, or ask the AI to use placeholder variables like k_on=0.1, k_off=1.0].

3. **The "Dark Ventricle" Geometry Mask:**
   - I have (or can generate) a 3D binary mask of the worm head separating "Sensor-expressing Tissue" from "Sensor-free Fluid Cavities".
   - Inside Fluid: Reuptake U(x) = 0, Total_Sensor = 0 (serotonin diffuses invisibly at D_free).
   - Inside Tissue: Reuptake U(x) >= 0, Total_Sensor > 0 (serotonin diffuses at D_eff and binds to the sensor).

### Governing Partial Differential Equation (PDE)
For free extracellular serotonin concentration C(x, y, z, t):
dC/dt = D * Del^2(C) - (Sensor Binding Term) + R(x) - U(x)

Where:
- Del^2(C) is the 3D Laplacian (spatial diffusion).
- R(x) is a spatial map of Release Sites (sources).
- U(x) is a spatial map of Reuptake Sites (sinks).

### What I Need from You
Please design a modular, object-oriented Python framework (using NumPy, SciPy, and an appropriate solver or simple explicit finite-difference scheme) that includes:

1. **Grid Setup & Masking:** A class to ingest the 4D array and a 3D binary structural mask, setting up the spatial grid boundaries and assigning localized D values (D_free vs D_eff) based on the mask.
2. **The Forward Simulation Loop:** A function that takes a hypothesized spatial map of release sites R(x) and reuptake weights U(x), steps through time (dt << 500ms for numerical stability), computes the PDE for free 5-HT, passes it through the sensor binding ODE, and outputs a simulated 4D sensor fluorescence array downsampled to 500ms frames.
3. **An Optimization/Loss Function:** A routine to compute the mean squared error (MSE) between the simulated sensor fluorescence and my real imaging data. 

Keep the code highly commented, optimized for performance (vectorized NumPy operations where possible), and break it down into logical steps so we can implement and debug it sequentially.