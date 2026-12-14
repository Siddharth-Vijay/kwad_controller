# Data-Driven Gain-Scheduled PID Controller for Quadrotor Research

## Overview

This research implementation develops a **data-driven gain-scheduled PID controller** for quadrotor drones simulated in PX4 SITL. The system executes multiple flight phases with continuous gain scheduling, logs comprehensive telemetry, and uses post-flight analysis to compute optimal PID gains.

### Key Features

- ✈️ **Six flight phases**: Takeoff → Hover → Climb → Cruise → Descent → Landing
- 📊 **Comprehensive data logging**: State, setpoints, errors, PID outputs, motor commands
- 🔄 **Smooth gain transitions**: Cosine interpolation between phases
- 📈 **Performance metrics**: Settling time, overshoot, RMSE, control effort
- 🎯 **Automated gain optimization**: Multi-objective cost function
- 📉 **Visualization suite**: Trajectory tracking, error analysis, gain scheduling plots

## System Architecture

```
┌─────────────────────────────────────────────────────┐
│                  PX4 SITL Simulator                 │
│            (Gazebo or Headless Mode)                │
└───────────────────┬─────────────────────────────────┘
                    │ Micro XRCE-DDS
                    ↓
┌─────────────────────────────────────────────────────┐
│         Gain-Scheduled Flight Controller            │
│  - Phase state machine                              │
│  - Continuous gain scheduling                       │
│  - PID control (altitude, position, attitude)       │
│  - Comprehensive data logging                       │
└───────────────────┬─────────────────────────────────┘
                    │ CSV logs
                    ↓
┌─────────────────────────────────────────────────────┐
│          Gain Analysis & Optimization               │
│  - Performance metric computation                   │
│  - Multi-objective gain optimization                │
│  - Visualization generation                         │
│  - Optimized config generation                      │
└─────────────────────────────────────────────────────┘
```

## Installation

### Prerequisites

```bash
# ROS 2 (Humble or later)
# PX4 SITL with Micro XRCE-DDS
# Python 3.8+

# Install Python dependencies
pip install numpy pandas matplotlib scipy pyyaml seaborn
```

### File Structure

```
ros2_ws/src/kwad/
├── config/
│   ├── gain_scheduled_config.yaml      # Initial configuration
│   └── optimized_config.yaml           # Generated after analysis
├── log/
│   ├── flight_data_YYYYMMDD_HHMMSS.csv # Flight logs
│   └── analysis_plots/                 # Generated plots
├── gain_scheduled_controller.py        # Flight controller
└── gain_analyzer.py                    # Analysis tool
```

## Usage

### Step 1: Run Flight Experiment

```bash
# Terminal 1: Start PX4 SITL
cd ~/PX4-Autopilot
make px4_sitl gazebo  # or gazebo-classic

# Terminal 2: Start Micro XRCE-DDS Agent
MicroXRCEAgent udp4 -p 8888

# Terminal 3: Run gain-scheduled controller
cd ~/ros2_ws
source install/setup.bash
ros2 run kwad gain_scheduled_controller config/gain_scheduled_config.yaml
```

**What happens:**
- Controller arms and enters offboard mode
- Executes all 6 flight phases sequentially
- Logs comprehensive data at 50Hz (default dt=0.02)
- Saves timestamped CSV log on completion

### Step 2: Analyze Data and Optimize Gains

```bash
# Run analysis on collected data
python3 gain_analyzer.py log/flight_data_20250113_143022.csv \
    --config-output config/optimized_config.yaml \
    --plot-dir log/analysis_plots \
    --report log/analysis_report.txt
```

**Outputs:**
- `optimized_config.yaml`: New configuration with optimized gains
- `analysis_plots/`: Comprehensive visualization plots
- `analysis_report.txt`: Detailed performance analysis

### Step 3: Validate Optimized Gains

```bash
# Run controller with optimized gains
ros2 run kwad gain_scheduled_controller config/optimized_config.yaml

# Compare performance
python3 gain_analyzer.py log/flight_data_YYYYMMDD_HHMMSS.csv
```

## Flight Phases

### 1. TAKEOFF (8 seconds)
- **Objective**: Vertical climb from ground to 5m altitude
- **Trajectory**: Straight vertical ascent
- **Key Metrics**: Rise time, overshoot, settling time
- **Gain Characteristics**: Higher Kp for fast response, moderate Kd for damping

### 2. HOVER (15 seconds)
- **Objective**: Maintain position with small perturbations
- **Trajectory**: Step perturbations in ±X, ±Y directions (0.3m amplitude)
- **Key Metrics**: Position hold accuracy, disturbance rejection
- **Gain Characteristics**: Balanced gains for stability

### 3. CLIMB (10 seconds)
- **Objective**: Ascend from 5m to 10m altitude
- **Trajectory**: Vertical step change
- **Key Metrics**: Tracking accuracy, control effort
- **Gain Characteristics**: Aggressive Kp for tracking, higher Kd to prevent overshoot

### 4. CRUISE (30 seconds)
- **Objective**: Follow figure-8 trajectory at 10m altitude
- **Trajectory**: Parametric figure-8 (R=3m, speed=2m/s)
- **Key Metrics**: Path following error, smoothness
- **Gain Characteristics**: Higher position gains with integral action

### 5. DESCENT (10 seconds)
- **Objective**: Descend from 10m to 5m altitude
- **Trajectory**: Controlled altitude decrease
- **Key Metrics**: Descent rate control, stability
- **Gain Characteristics**: Moderate gains for smooth descent

### 6. LANDING (8 seconds)
- **Objective**: Gentle touchdown from 5m to ground
- **Trajectory**: Gradual altitude reduction
- **Key Metrics**: Touchdown velocity, position accuracy
- **Gain Characteristics**: Lower gains for gentle landing

## Performance Metrics

### Tracking Performance
- **RMSE** (Root Mean Square Error): Overall tracking accuracy
- **MAE** (Mean Absolute Error): Average tracking error
- **Max Error**: Peak deviation from reference

### Time-Domain Metrics
- **Settling Time (ts)**: Time to reach ±2% of reference and stay there
- **Rise Time (tr)**: Time from 10% to 90% of reference change
- **Overshoot (%OS)**: Maximum overshoot as percentage of reference change

### Control Quality
- **Steady-State Error (ess)**: Average error in final 20% of phase
- **Control Effort**: RMS of thrust and torque commands
- **Motor Utilization**: Mean and standard deviation of motor commands

## Gain Scheduling Methodology

### Continuous Scheduling Function

Gains transition smoothly between phases using **cosine interpolation**:

```python
α = 0.5 × (1 - cos(π × t_normalized))
gain(t) = (1-α) × gain_current + α × gain_next
```

**Benefits:**
- Eliminates discontinuous jumps in control signals
- Reduces excitation of unmodeled dynamics
- Improves passenger comfort (for real applications)

### Phase-Specific Tuning Strategy

| Phase | Altitude | Position | Attitude | Rationale |
|-------|----------|----------|----------|-----------|
| **Takeoff** | High Kp, High Kd | Low gains | Moderate | Fast vertical response |
| **Hover** | Moderate, Low Ki | Balanced | Balanced | Disturbance rejection |
| **Climb** | Very High Kp | Low-Moderate | Higher Kd | Aggressive tracking |
| **Cruise** | Low Kp | High Kp, Add Ki | Aggressive | Path following |
| **Descent** | Moderate Kp | Moderate | Moderate | Controlled descent |
| **Landing** | Low Kp | Low gains | Gentle | Soft touchdown |

## Optimization Algorithm

The gain analyzer uses **differential evolution** to minimize a multi-objective cost function:

```
J = w₁×RMSE + w₂×RMS_control + w₃×ts + w₄×OS

where:
  w₁ = 1.0 (tracking accuracy)
  w₂ = 0.3 (control effort)
  w₃ = 0.5 (settling time)
  w₄ = 0.7 (overshoot)
```

**Constraints:**
- Gains bounded to ±200% of current values
- Positive definiteness (Kp, Ki, Kd ≥ 0)
- Maximum 100 iterations per phase

## Data Logging Schema

Each CSV log contains ~50 columns per timestep:

| Category | Variables |
|----------|-----------|
| **Meta** | timestamp, phase, phase_elapsed, transition_factor |
| **State** | x, y, z, vx, vy, vz, roll, pitch, yaw, p, q, r |
| **Setpoints** | x_ref, y_ref, z_ref, phi_ref, theta_ref, psi_ref |
| **Errors** | x_err, y_err, z_err, phi_err, theta_err, psi_err |
| **PID Components** | alt_p/i/d, pos_x_p/i/d, pos_y_p/i/d |
| **Control** | U1, tau_phi, tau_theta, tau_psi |
| **Motors** | motor_0, motor_1, motor_2, motor_3 |
| **Gains** | alt_kp/ki/kd, pos_x_kp/ki/kd, ..., roll/pitch/yaw gains |

## Visualization Outputs

### 1. Trajectory Tracking (trajectory_tracking.png)
6-panel plot showing altitude tracking for each phase

### 2. Performance Metrics (performance_metrics.png)
Bar charts comparing RMSE, settling time, overshoot, control effort

### 3. Gain Scheduling (gain_scheduling.png)
Time-series showing how gains evolve throughout flight

### 4. Control Effort (control_effort.png)
Thrust and torque commands over time

### 5. Error Analysis (error_analysis.png)
Tracking errors for all 6 DOF

## Research Applications

### For Your Paper

1. **Hypothesis**: "Gain scheduling improves performance compared to fixed gains"
   - Compare flight with optimized gain scheduling vs. single fixed gain set
   - Quantify improvements in settling time, overshoot, control effort

2. **Contribution**: "Data-driven offline optimization achieves adaptive-like performance"
   - Show that offline-tuned scheduling rivals online adaptive control
   - Maintain interpretability and guaranteed stability

3. **Key Results to Report**:
   - Percentage reduction in RMSE across phases
   - Reduction in control effort (energy efficiency)
   - Improvement in settling time (responsiveness)
   - Reduction in overshoot (safety margins)

### Experimental Variants

```bash
# Baseline: Fixed gains (no scheduling)
# Use hover gains for all phases
ros2 run kwad gain_scheduled_controller config/fixed_gains_config.yaml

# Experimental: Optimized gain scheduling
ros2 run kwad gain_scheduled_controller config/optimized_config.yaml

# Compare results
python3 compare_experiments.py log/fixed_*.csv log/optimized_*.csv
```

## Tuning Tips

### If performance is poor:

1. **High overshoot**: Increase Kd, decrease Kp
2. **Slow response**: Increase Kp, check Ki for steady-state
3. **Oscillations**: Decrease Kp and Ki, increase Kd
4. **Steady-state error**: Add small Ki (start with 0.1)
5. **Control saturation**: Reduce all gains proportionally

### Safety considerations:

- Always test in simulation first
- Monitor `max_angle_ref` (default 20°) for aggressive maneuvers
- Emergency shutdown triggers at 45° roll/pitch
- Start with conservative gains and iterate

## Advanced Features

### Custom Trajectory Input

Modify `generate_setpoints()` in the controller:

```python
elif phase == "CRUISE":
    # Custom trajectory (e.g., circular, spiral)
    R = 5.0
    omega = 0.5
    setpoints['x'] = R * np.cos(omega * elapsed_time)
    setpoints['y'] = R * np.sin(omega * elapsed_time)
    setpoints['z'] = -10.0 - 2.0 * np.sin(omega * elapsed_time)  # Spiral
```

### Real-Time Gain Adjustment

While running, edit `gain_scheduled_config.yaml` and reload:

```python
# In controller node (add keyboard callback)
if keyboard.is_pressed('r'):
    self.reload_config()
```

## Troubleshooting

### Controller doesn't arm
- Check PX4 is in SITL mode
- Verify XRCE-DDS agent is running
- Ensure QoS profiles match

### No data logged
- Controller saves on clean shutdown (Ctrl+C)
- Check write permissions for log directory
- Verify `save_flight_data()` is called

### Analysis fails
- Ensure CSV has all required columns
- Check for NaN values in critical columns
- Verify phase names match exactly

### Poor optimization results
- Increase iteration count (`maxiter=200`)
- Widen bounds if gains hit limits
- Check cost function weights match priorities

## Citation

If you use this code in your research, please cite:

```
Siddharth Vijay, "Data-Driven Gain-Scheduled PID Control for Quadrotor UAVs,"
2025
```

## License

[Specify your license]

## Contact

siddharth.vijay1803@gmail.com

---

**Note**: This is a research tool. Always validate in simulation before real-world deployment.