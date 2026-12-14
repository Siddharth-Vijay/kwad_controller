#!/usr/bin/env python3

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal, optimize
from scipy.interpolate import interp1d
import yaml
import os
from datetime import datetime
import seaborn as sns


class GainAnalyzer:
    """
    Analyzes flight data and generates optimized PID gains for each phase.
    Modified for 5 phases: TAKEOFF, CLIMB, HOVER, DESCENT, LANDING
    """
    
    def __init__(self, log_file):
        self.log_file = log_file
        self.df = pd.read_csv(log_file)
        self.phases = self.df['phase'].unique()
        
        print(f"Loaded data from: {log_file}")
        print(f"Total samples: {len(self.df)}")
        print(f"Phases: {self.phases}")
        print(f"Duration: {self.df['timestamp'].max():.2f} seconds")
        
        self.phase_data = {}
        for phase in self.phases:
            self.phase_data[phase] = self.df[self.df['phase'] == phase]
        
        self.performance_metrics = {}
        self.optimized_gains = {}
    
    def compute_performance_metrics(self, phase):
        """Compute comprehensive performance metrics for a given phase."""
        data = self.phase_data[phase]
        
        if len(data) < 10:
            print(f"Warning: Insufficient data for phase {phase}")
            return None
        
        metrics = {
            'phase': phase,
            'duration': data['phase_elapsed'].max(),
            'samples': len(data)
        }
        
        # Altitude metrics
        metrics.update(self._analyze_tracking(
            data, 'z', 'z_ref', prefix='altitude'))
        
        # Position X metrics
        metrics.update(self._analyze_tracking(
            data, 'x', 'x_ref', prefix='position_x'))
        
        # Position Y metrics
        metrics.update(self._analyze_tracking(
            data, 'y', 'y_ref', prefix='position_y'))
        
        # Attitude metrics
        metrics.update(self._analyze_tracking(
            data, 'roll', 'phi_ref', prefix='roll', is_angle=True))
        metrics.update(self._analyze_tracking(
            data, 'pitch', 'theta_ref', prefix='pitch', is_angle=True))
        metrics.update(self._analyze_tracking(
            data, 'yaw', 'psi_ref', prefix='yaw', is_angle=True))
        
        # Control effort
        metrics['control_effort_thrust'] = np.sqrt(np.mean(data['U1']**2))
        metrics['control_effort_roll'] = np.sqrt(np.mean(data['tau_phi']**2))
        metrics['control_effort_pitch'] = np.sqrt(np.mean(data['tau_theta']**2))
        metrics['control_effort_yaw'] = np.sqrt(np.mean(data['tau_psi']**2))
        
        # Motor usage
        for i in range(4):
            motor_col = f'motor_{i}'
            metrics[f'motor_{i}_mean'] = data[motor_col].mean()
            metrics[f'motor_{i}_std'] = data[motor_col].std()
        
        # Velocity metrics
        metrics['velocity_rms'] = np.sqrt(np.mean(
            data['vx']**2 + data['vy']**2 + data['vz']**2))
        
        # Angular velocity metrics
        metrics['angular_velocity_rms'] = np.sqrt(np.mean(
            data['p']**2 + data['q']**2 + data['r']**2))
        
        return metrics
    
    def _analyze_tracking(self, data, actual_col, ref_col, prefix, is_angle=False):
        """Analyze tracking performance for a single variable."""
        metrics = {}
        
        actual = data[actual_col].values
        ref = data[ref_col].values
        time = data['phase_elapsed'].values
        
        # Handle angle wrapping
        if is_angle:
            error = self._wrap_angle(ref - actual)
        else:
            error = ref - actual
        
        # RMSE
        metrics[f'{prefix}_rmse'] = np.sqrt(np.mean(error**2))
        
        # Mean absolute error
        metrics[f'{prefix}_mae'] = np.mean(np.abs(error))
        
        # Max error
        metrics[f'{prefix}_max_error'] = np.max(np.abs(error))
        
        # Settling time (2% criterion)
        settling_threshold = 0.02 * np.abs(ref[-1] - ref[0]) if len(ref) > 1 else 0.02
        if settling_threshold < 1e-6:
            settling_threshold = 0.02
        
        settled_indices = np.where(np.abs(error) <= settling_threshold)[0]
        if len(settled_indices) > len(error) * 0.1:
            settled_groups = np.split(settled_indices, 
                np.where(np.diff(settled_indices) != 1)[0] + 1)
            longest_group = max(settled_groups, key=len)
            if len(longest_group) > 5:
                metrics[f'{prefix}_settling_time'] = time[longest_group[0]]
            else:
                metrics[f'{prefix}_settling_time'] = time[-1]
        else:
            metrics[f'{prefix}_settling_time'] = time[-1]
        
        # Overshoot
        if len(ref) > 1:
            ref_change = ref[-1] - ref[0]
            if abs(ref_change) > 1e-6:
                overshoot = (np.max(actual) - ref[-1]) if ref_change > 0 else (ref[-1] - np.min(actual))
                metrics[f'{prefix}_overshoot'] = max(0, overshoot / abs(ref_change) * 100)
            else:
                metrics[f'{prefix}_overshoot'] = 0.0
        else:
            metrics[f'{prefix}_overshoot'] = 0.0
        
        # Rise time (10% to 90%)
        if len(ref) > 1 and abs(ref[-1] - ref[0]) > 1e-6:
            ref_range = ref[-1] - ref[0]
            val_10 = ref[0] + 0.1 * ref_range
            val_90 = ref[0] + 0.9 * ref_range
            
            if ref_range > 0:
                idx_10 = np.where(actual >= val_10)[0]
                idx_90 = np.where(actual >= val_90)[0]
            else:
                idx_10 = np.where(actual <= val_10)[0]
                idx_90 = np.where(actual <= val_90)[0]
            
            if len(idx_10) > 0 and len(idx_90) > 0:
                metrics[f'{prefix}_rise_time'] = time[idx_90[0]] - time[idx_10[0]]
            else:
                metrics[f'{prefix}_rise_time'] = time[-1]
        else:
            metrics[f'{prefix}_rise_time'] = 0.0
        
        # Steady-state error (last 20% of phase)
        steady_start = int(len(error) * 0.8)
        if steady_start < len(error):
            metrics[f'{prefix}_steady_state_error'] = np.mean(np.abs(error[steady_start:]))
        else:
            metrics[f'{prefix}_steady_state_error'] = np.mean(np.abs(error))
        
        return metrics
    
    def _wrap_angle(self, angle):
        """Wrap angle to [-pi, pi]"""
        return (angle + np.pi) % (2 * np.pi) - np.pi
    
    def optimize_gains_for_phase(self, phase, controller_type='altitude'):
        """Optimize PID gains for a specific phase and controller."""
        data = self.phase_data[phase]

        controller_map = {
            'altitude': {'actual': 'z', 'ref': 'z_ref', 'is_angle': False},
            'position_x': {'actual': 'x', 'ref': 'x_ref', 'is_angle': False},
            'position_y': {'actual': 'y', 'ref': 'y_ref', 'is_angle': False},
            'roll_angle': {'actual': 'roll', 'ref': 'phi_ref', 'is_angle': True},
            'pitch_angle': {'actual': 'pitch', 'ref': 'theta_ref', 'is_angle': True},
            'yaw_angle': {'actual': 'yaw', 'ref': 'psi_ref', 'is_angle': True}
        }

        if controller_type not in controller_map:
            print(f"Unknown controller type: {controller_type}")
            return None

        info = controller_map[controller_type]
        actual = np.array(data[info['actual']])
        ref = np.array(data[info['ref']])
        time = np.array(data['phase_elapsed'])
        dt = np.mean(np.diff(time)) if len(time) > 1 else 0.02

        if info['is_angle']:
            error = self._wrap_angle(ref - actual)
        else:
            error = ref - actual

        # Identify prefix dynamically
        if controller_type == 'altitude':
            prefix = 'alt'
        elif controller_type.startswith('position'):
            prefix = 'pos_x' if controller_type == 'position_x' else 'pos_y'
        else:
            prefix = controller_type.split('_')[0]

        try:
            current_gains = {
                'kp': float(data[f'{prefix}_kp'].iloc[0]),
                'ki': float(data[f'{prefix}_ki'].iloc[0]),
                'kd': float(data[f'{prefix}_kd'].iloc[0])
            }
        except KeyError:
            print(f"Missing gain columns for {controller_type} in phase {phase}, skipping.")
            return None

        # Define cost function
        def cost_function(gains):
            kp, ki, kd = gains
            integral = 0.0
            prev_error = error[0] if len(error) > 0 else 0.0
            control_signals = []

            for e in error:
                integral += e * dt
                derivative = (e - prev_error) / dt
                control = kp * e + ki * integral + kd * derivative
                control_signals.append(control)
                prev_error = e

            control_signals = np.array(control_signals)
            tracking_cost = np.sqrt(np.mean(error**2))
            control_effort = np.sqrt(np.mean(control_signals**2))
            settling_cost = self._compute_settling_cost(error, time)
            overshoot_cost = self._compute_overshoot_cost(actual, ref)
            return (1.0 * tracking_cost +
                    0.3 * control_effort +
                    0.5 * settling_cost +
                    0.7 * overshoot_cost)

        initial_cost = cost_function([current_gains['kp'], current_gains['ki'], current_gains['kd']])

        # Define search bounds
        bounds = [
            (current_gains['kp'] * 0.3, current_gains['kp'] * 3.0),
            (current_gains['ki'] * 0.1, current_gains['ki'] * 10.0) if current_gains['ki'] > 0 else (0.0, 1.0),
            (current_gains['kd'] * 0.3, current_gains['kd'] * 3.0)
        ]

        # Optimize using differential evolution
        result = optimize.differential_evolution(
            cost_function,
            bounds,
            maxiter=100,
            seed=42,
            atol=1e-6,
            tol=1e-6
        )

        optimized_gains = {
            'kp': result.x[0],
            'ki': result.x[1],
            'kd': result.x[2],
            'cost': result.fun
        }

        improvement = ((initial_cost - result.fun) / initial_cost * 100) if initial_cost > 1e-9 else 0
        print(f"  {controller_type:12s} | Initial: {initial_cost:.5f} | Optimized: {result.fun:.5f} | "
            f"Improvement: {improvement:.2f}%")

        optimized_gains['improvement_percent'] = improvement
        return optimized_gains
    
    def _compute_settling_cost(self, error, time, threshold=0.02):
        """Compute settling time cost"""
        settled = np.abs(error) <= threshold * np.max(np.abs(error))
        if np.any(settled):
            settling_idx = np.where(settled)[0]
            if len(settling_idx) > len(error) * 0.1:
                return time[settling_idx[0]]
        return time[-1]
    
    def _compute_overshoot_cost(self, actual, ref):
        """Compute overshoot cost"""
        if len(ref) > 1:
            ref_change = ref[-1] - ref[0]
            if abs(ref_change) > 1e-6:
                overshoot = (np.max(actual) - ref[-1]) if ref_change > 0 else (ref[-1] - np.min(actual))
                return max(0, overshoot / abs(ref_change))
        return 0.0
    
    def analyze_all_phases(self):
        """Analyze performance for all phases"""
        print("\n" + "="*70)
        print("PERFORMANCE ANALYSIS")
        print("="*70)
        
        for phase in self.phases:
            metrics = self.compute_performance_metrics(phase)
            if metrics:
                self.performance_metrics[phase] = metrics
                
                print(f"\n--- {phase} ---")
                print(f"Duration: {metrics['duration']:.2f}s")
                print(f"Altitude - RMSE: {metrics['altitude_rmse']:.4f}, Settling: {metrics['altitude_settling_time']:.2f}s, Overshoot: {metrics['altitude_overshoot']:.2f}%")
                print(f"Position X - RMSE: {metrics['position_x_rmse']:.4f}, MAE: {metrics['position_x_mae']:.4f}")
                print(f"Position Y - RMSE: {metrics['position_y_rmse']:.4f}, MAE: {metrics['position_y_mae']:.4f}")
                print(f"Roll - RMSE: {np.rad2deg(metrics['roll_rmse']):.2f}°")
                print(f"Pitch - RMSE: {np.rad2deg(metrics['pitch_rmse']):.2f}°")
                print(f"Control Effort - Thrust: {metrics['control_effort_thrust']:.2f}")
    
    def optimize_all_gains(self):
        """Optimize gains for all controllers across all active phases"""
        print("\n" + "="*70)
        print("GAIN OPTIMIZATION")
        print("="*70)

        controllers = [
            'altitude', 'position_x', 'position_y',
            'roll_angle', 'pitch_angle', 'yaw_angle'
        ]

        for phase in self.phases:
            if phase in ['IDLE', 'EMERGENCY', 'COMPLETE']:
                continue

            print(f"\n--- Optimizing {phase} ---")
            phase_gains = {}

            for controller in controllers:
                gains = self.optimize_gains_for_phase(phase, controller)
                if gains:
                    phase_gains[controller] = gains

            self.optimized_gains[phase] = phase_gains
    
    def generate_config_file(self, output_file='optimized_config.yaml'):
        """Generate YAML config with optimized gains"""
        base_config = {
            'quadcopter': {
                'mass': 1.5, 'gravity': 9.81, 'arm_length': 0.25,
                'inertia': {'Ixx': 0.029, 'Iyy': 0.029, 'Izz': 0.055}
            },
            'motors': {
                'k_thrust': 8.54858e-06, 'k_torque': 0.016, 'max_motor_speed': 838
            },
            'control': {'dt': 0.02},
            'flight_phases': {
                'takeoff': {'duration': 8.0, 'target_altitude': -5.0},
                'climb': {'duration': 10.0, 'target_altitude': -10.0},
                'hover': {'duration': 15.0, 'target_altitude': -10.0},
                'descent': {'duration': 10.0, 'target_altitude': -5.0},
                'landing': {'duration': 8.0}
            },
            'safety': {
                'max_roll_angle': 45.0, 'max_pitch_angle': 45.0, 
                'max_angle_ref': 20.0
            },
            'gain_scheduling': {}
        }
        
        # Populate with optimized gains
        phase_map = {
            'TAKEOFF': 'takeoff',
            'CLIMB': 'climb',
            'HOVER': 'hover',
            'DESCENT': 'descent',
            'LANDING': 'landing'
        }
        
        for controller in ['altitude', 'position_x', 'position_y', 
                          'roll_angle', 'pitch_angle', 'yaw_angle']:
            base_config['gain_scheduling'][controller] = {}
            
            for phase_upper, phase_lower in phase_map.items():
                if phase_upper in self.optimized_gains:
                    gains = self.optimized_gains[phase_upper].get(controller, {})
                    base_config['gain_scheduling'][controller][phase_lower] = {
                        'kp': float(gains.get('kp', 1.0)),
                        'ki': float(gains.get('ki', 0.0)),
                        'kd': float(gains.get('kd', 0.0))
                    }
                else:
                    base_config['gain_scheduling'][controller][phase_lower] = {
                        'kp': 1.0, 'ki': 0.0, 'kd': 0.0
                    }
        
        # Add rate gains
        for rate in ['roll_rate', 'pitch_rate', 'yaw_rate']:
            base_config['gain_scheduling'][rate] = {'kp': 0.02}
        
        with open(output_file, 'w') as f:
            yaml.dump(base_config, f, default_flow_style=False, sort_keys=False)
        
        print(f"\nOptimized configuration saved to: {output_file}")
    
    def plot_comprehensive_analysis(self, output_dir='analysis_plots'):
        """Generate comprehensive visualization plots"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Z and Z_ref for all phases
        self._plot_altitude_tracking(output_dir)
        
        # 2. Gain scheduling for altitude Kp, Ki, Kd
        self._plot_altitude_gain_scheduling(output_dir)
        
        # 3. Control effort analysis
        self._plot_control_effort(output_dir)
        
        # 4. Performance metrics comparison
        self._plot_performance_metrics(output_dir)
        
        # 5. Error analysis
        self._plot_error_analysis(output_dir)
        
        print(f"\nPlots saved to: {output_dir}/")
    
    def _plot_altitude_tracking(self, output_dir):
        """Plot Z and Z_ref for all phases (2×3 grid, 5 phases → last cell empty)"""
        phases_to_plot = ['TAKEOFF', 'CLIMB', 'HOVER', 'DESCENT', 'LANDING']
        fig, axes = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)
        fig.suptitle('Altitude Tracking (Z vs Z_ref) - All Phases',
                     fontsize=16, fontweight='bold')

        for idx, phase in enumerate(phases_to_plot):
            row, col = divmod(idx, 3)
            ax = axes[row, col] if idx < 5 else axes[1, 2]   # last cell stays empty

            if phase not in self.phase_data:
                ax.text(0.5, 0.5, f'{phase}\n(No Data)',
                        ha='center', va='center', transform=ax.transAxes, fontsize=14)
                ax.set_title(phase, fontweight='bold')
                continue

            data = self.phase_data[phase]
            time = data['phase_elapsed'].values
            z = data['z'].values
            z_ref = data['z_ref'].values

            ax.plot(time, z, label='Actual Z', linewidth=2, color='blue')
            ax.plot(time, z_ref, '--', label='Reference Z', linewidth=2, color='red')
            ax.set_title(phase, fontweight='bold', fontsize=12)
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Altitude (m)')
            ax.legend(loc='best')
            ax.grid(True, alpha=0.3)

        # hide the unused subplot
        if len(phases_to_plot) < 6:
            axes[1, 2].axis('off')

        plt.savefig(os.path.join(output_dir, 'altitude_tracking.png'),
                    dpi=300, bbox_inches='tight')
        plt.close(fig)
    
    def _plot_altitude_gain_scheduling(self, output_dir):
        """Plot altitude Kp, Ki, Kd gain scheduling over time"""
        fig, axes = plt.subplots(3, 1, figsize=(14, 10))
        fig.suptitle('Altitude Gain Scheduling (Kp, Ki, Kd) - All Phases', fontsize=16, fontweight='bold')
        
        time = self.df['timestamp'].values
        
        gains_to_plot = [
            ('alt_kp', 'Altitude Kp', 'darkgreen'),
            ('alt_ki', 'Altitude Ki', 'darkorange'),
            ('alt_kd', 'Altitude Kd', 'darkblue')
        ]
        
        for idx, (gain_key, gain_label, color) in enumerate(gains_to_plot):
            ax = axes[idx]
            ax.plot(time, self.df[gain_key].values, linewidth=2, color=color)
            ax.set_ylabel(gain_label, fontsize=11, fontweight='bold')
            ax.set_xlabel('Time (s)', fontsize=10)
            ax.grid(True, alpha=0.3)
            
            # Add phase boundaries
            phase_colors = {'TAKEOFF': 'red', 'CLIMB': 'blue', 'HOVER': 'yellow', 'DESCENT': 'orange', 'LANDING': 'green'}
            for phase in self.phases:
                if phase in self.phase_data and phase != 'IDLE':
                    phase_time = self.phase_data[phase]['timestamp'].iloc[0]
                    ax.axvline(phase_time, color=phase_colors.get(phase, 'gray'), 
                              linestyle='--', alpha=0.6, linewidth=1.5)
                    ax.figure.canvas.draw_idle()
                    ymin, ymax = ax.get_ylim()
                    text_y = ymax - 0.05 * (ymax - ymin)
                    ax.text(phase_time, text_y, phase,
                    rotation=90, verticalalignment='top',
                    fontsize=9, fontweight='bold',
                    color=phase_colors.get(phase, 'gray'))
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'altitude_gain_scheduling.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_control_effort(self, output_dir):
        """Plot control effort analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Control Effort Analysis', fontsize=16, fontweight='bold')
        
        time = self.df['timestamp'].values
        
        signals = [
            ('U1', 'Thrust (N)', axes[0, 0], 'darkblue'),
            ('tau_phi', 'Roll Torque (N·m)', axes[0, 1], 'darkgreen'),
            ('tau_theta', 'Pitch Torque (N·m)', axes[1, 0], 'darkorange'),
            ('tau_psi', 'Yaw Torque (N·m)', axes[1, 1], 'darkred')
        ]
        
        for signal_key, signal_label, ax, color in signals:
            ax.plot(time, self.df[signal_key].values, linewidth=1, alpha=0.7, color=color)
            ax.set_xlabel('Time (s)', fontsize=10)
            ax.set_ylabel(signal_label, fontsize=10, fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            # Add phase boundaries
            for phase in ['TAKEOFF', 'CLIMB', 'HOVER', 'DESCENT', 'LANDING']:
                if phase in self.phase_data:
                    phase_time = self.phase_data[phase]['timestamp'].iloc[0]
                    ax.axvline(phase_time, color='gray', linestyle='--', alpha=0.4, linewidth=1)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'control_effort.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_performance_metrics(self, output_dir):
        """Plot performance metrics comparison"""
        if not self.performance_metrics:
            return
        
        phases = [p for p in ['TAKEOFF', 'CLIMB', 'HOVER', 'DESCENT', 'LANDING'] 
                 if p in self.performance_metrics]
        
        metrics_to_plot = [
            ('altitude_rmse', 'Altitude RMSE (m)'),
            ('altitude_settling_time', 'Settling Time (s)'),
            ('altitude_overshoot', 'Overshoot (%)'),
            ('control_effort_thrust', 'Thrust Effort (N)')
        ]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Performance Metrics by Phase', fontsize=16, fontweight='bold')
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        
        for idx, (metric_key, metric_label) in enumerate(metrics_to_plot):
            row, col = idx // 2, idx % 2
            ax = axes[row, col]
            
            values = [self.performance_metrics[p].get(metric_key, 0) for p in phases]
            bars = ax.bar(phases, values, color=colors[:len(phases)], alpha=0.7, edgecolor='black')
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=9)
            
            ax.set_title(metric_label, fontweight='bold', fontsize=11)
            ax.set_xlabel('Flight Phase', fontsize=10)
            ax.set_ylabel(metric_label, fontsize=10)
            ax.tick_params(axis='x', rotation=0)
            ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'performance_metrics.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_error_analysis(self, output_dir):
        """Plot tracking errors"""
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        fig.suptitle('Tracking Error Analysis', fontsize=16, fontweight='bold')
        
        time = self.df['timestamp'].values
        
        errors = [
            ('z_err', 'Altitude Error (m)', axes[0, 0], 'darkred'),
            ('x_err', 'Position X Error (m)', axes[0, 1], 'darkblue'),
            ('y_err', 'Position Y Error (m)', axes[1, 0], 'darkgreen'),
            ('phi_err', 'Roll Error (rad)', axes[1, 1], 'darkorange'),
            ('theta_err', 'Pitch Error (rad)', axes[2, 0], 'purple'),
            ('psi_err', 'Yaw Error (rad)', axes[2, 1], 'brown')
        ]
        
        for error_key, error_label, ax, color in errors:
            ax.plot(time, self.df[error_key].values, linewidth=1, alpha=0.7, color=color)
            ax.axhline(0, color='black', linestyle='--', linewidth=1)
            ax.set_xlabel('Time (s)', fontsize=10)
            ax.set_ylabel(error_label, fontsize=10, fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            # Add phase boundaries
            for phase in ['TAKEOFF', 'CLIMB', 'HOVER', 'DESCENT', 'LANDING']:
                if phase in self.phase_data:
                    phase_time = self.phase_data[phase]['timestamp'].iloc[0]
                    ax.axvline(phase_time, color='gray', linestyle='--', alpha=0.4, linewidth=1)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'error_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Analyze flight data and generate optimized PID gains (4 phases)')
    parser.add_argument('log_file', type=str, 
                       help='Path to flight log CSV file')
    parser.add_argument('--config-output', type=str, 
                       default='/home/roshogulla/ros2_ws/src/kwad/config/gains_config.yaml',
                       help='Output path for optimized configuration')
    parser.add_argument('--plot-dir', type=str, 
                       default='analysis_plots',
                       help='Directory for analysis plots')
    parser.add_argument('--skip-optimization', action='store_true',
                       help='Skip gain optimization (only analyze)')
    
    args = parser.parse_args()
    
    # Initialize analyzer
    analyzer = GainAnalyzer(args.log_file)
    
    # Analyze performance
    analyzer.analyze_all_phases()
    
    # Optimize gains
    if not args.skip_optimization:
        analyzer.optimize_all_gains()
        analyzer.generate_config_file(args.config_output)
    
    # Generate visualizations
    analyzer.plot_comprehensive_analysis(args.plot_dir)
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)
    print(f"Configuration: {args.config_output}")
    print(f"Plots: {args.plot_dir}/")


if __name__ == '__main__':
    main()