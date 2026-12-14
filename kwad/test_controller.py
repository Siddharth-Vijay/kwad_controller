#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
import numpy as np
import yaml
import os
import pandas as pd
from datetime import datetime

# PX4 message imports
from px4_msgs.msg import (
    ActuatorMotors,
    OffboardControlMode,
    VehicleCommand,
    VehicleControlMode,
    VehicleOdometry,
)


class GainScheduledController(Node):
    """
    Gain-Scheduled PID Controller for 5-Phase Flight:
    - TAKEOFF: Ground to 5m altitude
    - CLIMB: 5m to 10m altitude
    - HOVER: Hover at 10m with small perturbations
    - DESCENT: 10m back to 5m altitude
    - LANDING: 5m to ground
    """

    def __init__(self, config_file='gain_scheduled_config.yaml', 
                 log_dir='/home/roshogulla/ros2_ws/src/kwad/log/'):
        super().__init__('gain_scheduled_controller')

        self.config_file = config_file
        self.log_dir = log_dir
        self.load_config()

        # Create timestamped log file
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.log_file = os.path.join(log_dir, f'flight_data_{timestamp}.csv')
        
        # Configure QoS profile
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Publishers
        self.actuator_motors_pub = self.create_publisher(
            ActuatorMotors, '/fmu/in/actuator_motors', qos_profile)
        self.offboard_control_mode_pub = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', qos_profile)
        self.vehicle_command_pub = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', qos_profile)

        # Subscribers
        self.vehicle_control_mode_sub = self.create_subscription(
            VehicleControlMode, '/fmu/out/vehicle_control_mode',
            self.vehicle_control_mode_callback, qos_profile)
        self.vehicle_odometry_sub = self.create_subscription(
            VehicleOdometry, '/fmu/out/vehicle_odometry',
            self.vehicle_odometry_callback, qos_profile)

        # State variables
        self.state = np.zeros(12)  # [x, y, z, vx, vy, vz, phi, theta, psi, p, q, r]
        self.armed = False
        self.offboard_mode = False
        self.odometry_received = False
        
        # PID integrators
        self.z_int = 0.0
        self.phi_int = 0.0
        self.theta_int = 0.0
        self.psi_int = 0.0
        self.x_int = 0.0
        self.y_int = 0.0
        
        # Flight state machine
        self.flight_phase = "IDLE"
        self.phase_start_time = None
        self.start_time = None
        self.last_request = self.get_clock().now()
        
        # Phase-specific variables
        self.yaw_ref = 0.0
        
        # Data logging
        self.log_data = []
        
        # Timers
        dt = self.config['control']['dt']
        self.control_timer = self.create_timer(dt, self.control_loop)
        self.status_timer = self.create_timer(1.0, self.print_status)
        
        self.get_logger().info(f"Gain-Scheduled Controller initialized (4 phases)")
        self.get_logger().info(f"Log file: {self.log_file}")

    def load_config(self):
        """Load configuration with gain scheduling parameters"""
        try:
            with open(self.config_file, 'r') as file:
                self.config = yaml.safe_load(file)
            self.get_logger().info(f"Configuration loaded from {self.config_file}")
        except FileNotFoundError:
            self.get_logger().error(f"Config file {self.config_file} not found!")

    def get_scheduled_gains(self, phase, transition_factor=0.0):
        """
        Get PID gains with smooth transitions between phases.
        transition_factor: 0.0 (start of phase) to 1.0 (end of phase)
        """
        gains = {}
        
        # Define phase progression for 4 phases
        phase_order = ['takeoff', 'climb', 'hover', 'descent', 'landing']
        current_idx = phase_order.index(phase) if phase in phase_order else 0
        next_idx = min(current_idx + 1, len(phase_order) - 1)
        next_phase = phase_order[next_idx]
        
        # Smooth transition using cosine interpolation
        alpha = 0.5 * (1 - np.cos(np.pi * transition_factor))
        
        for controller in ['altitude', 'position_x', 'position_y', 
                          'roll_angle', 'pitch_angle', 'yaw_angle']:
            current_gains = self.config['gain_scheduling'][controller][phase]
            next_gains = self.config['gain_scheduling'][controller][next_phase]
            
            gains[controller] = {
                'kp': (1-alpha) * current_gains['kp'] + alpha * next_gains['kp'],
                'ki': (1-alpha) * current_gains['ki'] + alpha * next_gains['ki'],
                'kd': (1-alpha) * current_gains['kd'] + alpha * next_gains['kd']
            }
        
        # Rate gains don't change
        for rate in ['roll_rate', 'pitch_rate', 'yaw_rate']:
            gains[rate] = self.config['gain_scheduling'][rate]
        
        return gains

    def vehicle_control_mode_callback(self, msg):
        """Monitor vehicle control mode"""
        self.armed = msg.flag_armed
        self.offboard_mode = msg.flag_control_offboard_enabled

    def vehicle_odometry_callback(self, msg):
        """Update state from odometry"""
        # Position (NED)
        self.state[0:3] = msg.position[0:3]
        # Velocity (NED)
        self.state[3:6] = msg.velocity[0:3]
        
        # Quaternion to Euler
        w, x, y, z = msg.q[0], msg.q[1], msg.q[2], msg.q[3]
        norm = np.sqrt(w*w + x*x + y*y + z*z)
        if norm > 0:
            w, x, y, z = w/norm, x/norm, y/norm, z/norm
        
        # Roll, Pitch, Yaw
        self.state[6] = np.arctan2(2.0*(w*x + y*z), 1.0 - 2.0*(x*x + y*y))
        self.state[7] = np.arcsin(np.clip(2.0*(w*y - z*x), -1.0, 1.0))
        self.state[8] = np.arctan2(2.0*(w*z + x*y), 1.0 - 2.0*(y*y + z*z))
        
        # Angular velocities
        self.state[9:12] = msg.angular_velocity[0:3]
        
        self.odometry_received = True

    def arm_vehicle(self):
        """Send arm command"""
        msg = VehicleCommand()
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        msg.param1 = 1.0
        msg.command = VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.vehicle_command_pub.publish(msg)

    def set_offboard_mode(self):
        """Enable offboard mode"""
        msg = VehicleCommand()
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        msg.param1 = 1.0
        msg.param2 = 6.0
        msg.command = VehicleCommand.VEHICLE_CMD_DO_SET_MODE
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.vehicle_command_pub.publish(msg)

    def publish_offboard_control_mode(self):
        """Publish offboard control mode"""
        msg = OffboardControlMode()
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        msg.position = False
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        msg.direct_actuator = True
        self.offboard_control_mode_pub.publish(msg)

    def publish_actuator_motors(self, motor_values):
        """Publish motor commands"""
        msg = ActuatorMotors()
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        msg.control = [0.0] * 12
        msg.control[0:4] = [float(m) for m in motor_values]
        msg.reversible_flags = 0
        self.actuator_motors_pub.publish(msg)

    def altitude_pid(self, z_ref, gains, dt):
        """Altitude PID controller"""
        err = z_ref - self.state[2]
        self.z_int += err * dt
        self.z_int = np.clip(self.z_int, -5.0, 5.0)
        
        u_p = gains['kp'] * err
        u_i = gains['ki'] * self.z_int
        u_d = gains['kd'] * (0.0 - self.state[5])
        
        a_des = u_p + u_i + u_d
        U1 = self.config['quadcopter']['mass'] * (self.config['quadcopter']['gravity'] - a_des)
        
        min_thrust = 0.3 * self.config['quadcopter']['mass'] * self.config['quadcopter']['gravity']
        max_thrust = 2.0 * self.config['quadcopter']['mass'] * self.config['quadcopter']['gravity']
        
        return float(np.clip(U1, min_thrust, max_thrust)), u_p, u_i, u_d

    def position_pid(self, ref, state_idx, vel_idx, integrator, gains, dt):
        """Position PID controller"""
        err = ref - self.state[state_idx]
        integrator += err * dt
        integrator = np.clip(integrator, -0.5, 0.5)
        
        u_p = gains['kp'] * err
        u_i = gains['ki'] * integrator
        u_d = gains['kd'] * (0.0 - self.state[vel_idx])
        
        a_des = u_p + u_i + u_d
        return a_des, integrator, u_p, u_i, u_d

    def attitude_pid(self, phi_ref, theta_ref, psi_ref, gains, dt):
        """Cascaded attitude PID controller"""
        Ixx = self.config['quadcopter']['inertia']['Ixx']
        Iyy = self.config['quadcopter']['inertia']['Iyy']
        Izz = self.config['quadcopter']['inertia']['Izz']
        
        # Roll
        err_phi = phi_ref - self.state[6]
        self.phi_int += err_phi * dt
        self.phi_int = np.clip(self.phi_int, -0.5, 0.5)
        
        p_ref = (gains['roll_angle']['kp'] * err_phi +
                gains['roll_angle']['ki'] * self.phi_int -
                gains['roll_angle']['kd'] * self.state[9])
        rate_err_p = p_ref - self.state[9]
        tau_phi = Ixx * gains['roll_rate']['kp'] * rate_err_p
        
        # Pitch
        err_theta = theta_ref - self.state[7]
        self.theta_int += err_theta * dt
        self.theta_int = np.clip(self.theta_int, -0.5, 0.5)
        
        q_ref = (gains['pitch_angle']['kp'] * err_theta +
                gains['pitch_angle']['ki'] * self.theta_int -
                gains['pitch_angle']['kd'] * self.state[10])
        rate_err_q = q_ref - self.state[10]
        tau_theta = Iyy * gains['pitch_rate']['kp'] * rate_err_q
        
        # Yaw
        err_psi = psi_ref - self.state[8]
        self.psi_int += err_psi * dt
        self.psi_int = np.clip(self.psi_int, -0.5, 0.5)
        
        r_ref = (gains['yaw_angle']['kp'] * err_psi +
                gains['yaw_angle']['ki'] * self.psi_int -
                gains['yaw_angle']['kd'] * self.state[11])
        rate_err_r = r_ref - self.state[11]
        tau_psi = Izz * gains['yaw_rate']['kp'] * rate_err_r
        
        return tau_phi, tau_theta, tau_psi, err_phi, err_theta, err_psi

    def allocation_to_motors(self, U1, tau_phi, tau_theta, tau_psi):
        """Allocate thrust and torques to motors"""
        L = self.config['quadcopter']['arm_length']
        s = L / np.sqrt(2.0)
        k = self.config['motors']['k_torque']
        
        M = np.array([
            [1.0, 1.0, 1.0, 1.0],
            [-s, s, s, -s],
            [s, -s, s, -s],
            [k, k, -k, -k]
        ])
        
        desired = np.array([U1, tau_phi, tau_theta, tau_psi])
        
        try:
            f = np.linalg.solve(M, desired)
        except np.linalg.LinAlgError:
            f = np.linalg.pinv(M) @ desired
        
        f = np.clip(f, 0.0, None)
        
        k_thrust = self.config['motors']['k_thrust']
        max_speed = self.config['motors']['max_motor_speed']
        omega = np.sqrt(np.clip(f / k_thrust, 0.0, max_speed**2))
        motor_cmds = omega / max_speed
        
        return np.clip(motor_cmds, 0.0, 1.0).tolist()

    def generate_setpoints(self, phase, elapsed_time):
        """Generate setpoints for each flight phase"""
        setpoints = {'x': 0.0, 'y': 0.0, 'z': 0.0, 'yaw': self.state[8]}
        
        if phase == "IDLE":
            setpoints['z'] = 0.0
            setpoints['x'] = 0.0
            setpoints['y'] = 0.0
            
        elif phase == "TAKEOFF":
            setpoints['z'] = self.config['flight_phases']['takeoff']['target_altitude']
            setpoints['x'] = 0.0
            setpoints['y'] = 0.0
            
        elif phase == "CLIMB":
            setpoints['z'] = self.config['flight_phases']['climb']['target_altitude']
            setpoints['x'] = 0.0
            setpoints['y'] = 0.0

        elif phase == "HOVER":
            setpoints['z'] = self.config['flight_phases']['climb']['target_altitude']
            setpoints['x'] = 0.0
            setpoints['y'] = 0.0
            
        elif phase == "DESCENT":
            setpoints['z'] = self.config['flight_phases']['descent']['target_altitude']
            setpoints['x'] = 0.0
            setpoints['y'] = 0.0
            
        elif phase == "LANDING":
            # Gradual descent to ground
            landing_duration = self.config['flight_phases']['landing']['duration']
            progress = min(elapsed_time / landing_duration, 1.0)
            start_alt = self.config['flight_phases']['descent']['target_altitude']
            setpoints['z'] = start_alt * (1 - progress)
            setpoints['x'] = 0.0
            setpoints['y'] = 0.0
        
        return setpoints

    def safety_check(self):
        """Emergency shutoff if angles too large"""
        safety = self.config['safety']
        roll_deg = np.degrees(self.state[6])
        pitch_deg = np.degrees(self.state[7])
        
        if (abs(roll_deg) > safety['max_roll_angle'] or 
            abs(pitch_deg) > safety['max_pitch_angle']):
            self.get_logger().error(f"SAFETY TRIGGERED! Roll={roll_deg:.1f} Pitch={pitch_deg:.1f}")
            self.publish_actuator_motors([0.0, 0.0, 0.0, 0.0])
            self.flight_phase = "EMERGENCY"
            return False
        return True

    def control_loop(self):
        """Main control loop with gain scheduling"""
        current_time = self.get_clock().now()
        
        self.publish_offboard_control_mode()
        
        if not self.odometry_received:
            return
        
        # Auto-arm and set offboard
        if (current_time - self.last_request).nanoseconds > 2e9:
            if not self.armed:
                self.arm_vehicle()
            elif not self.offboard_mode:
                self.set_offboard_mode()
            self.last_request = current_time
        
        if not self.safety_check():
            return
        
        # Initialize timers
        if self.start_time is None:
            self.start_time = current_time
        
        total_elapsed = (current_time - self.start_time).nanoseconds / 1e9
        dt = self.config['control']['dt']
        
        # Phase state machine (4 phases)
        if self.flight_phase == "IDLE":
            altitude_reached = self.state[2] < -0.01
            if self.armed and self.offboard_mode and altitude_reached:
                self.flight_phase = "TAKEOFF"
                self.phase_start_time = current_time
                self.get_logger().info("=== PHASE: TAKEOFF ===")
        
        elif self.flight_phase == "TAKEOFF":
            phase_elapsed = (current_time - self.phase_start_time).nanoseconds / 1e9
            phase_duration = self.config['flight_phases']['takeoff']['duration']
            
            if phase_elapsed > phase_duration:
                self.flight_phase = "CLIMB"
                self.phase_start_time = current_time
                self.yaw_ref = self.state[8]
                self.get_logger().info("=== PHASE: CLIMB ===")
        
        elif self.flight_phase == "CLIMB":
            phase_elapsed = (current_time - self.phase_start_time).nanoseconds / 1e9
            phase_duration = self.config['flight_phases']['climb']['duration']
            
            if phase_elapsed > phase_duration:
                self.flight_phase = "HOVER"
                self.phase_start_time = current_time
                self.get_logger().info("=== PHASE: HOVER ===")

        elif self.flight_phase == "HOVER":
            phase_elapsed = (current_time - self.phase_start_time).nanoseconds / 1e9
            phase_duration = self.config['flight_phases']['hover']['duration']
            
            if phase_elapsed > phase_duration:
                self.flight_phase = "DESCENT"
                self.phase_start_time = current_time
                self.get_logger().info("=== PHASE: DESCENT ===")
        
        elif self.flight_phase == "DESCENT":
            phase_elapsed = (current_time - self.phase_start_time).nanoseconds / 1e9
            phase_duration = self.config['flight_phases']['descent']['duration']
            
            if phase_elapsed > phase_duration:
                self.flight_phase = "LANDING"
                self.phase_start_time = current_time
                self.get_logger().info("=== PHASE: LANDING ===")
        
        elif self.flight_phase == "LANDING":
            phase_elapsed = (current_time - self.phase_start_time).nanoseconds / 1e9
            phase_duration = self.config['flight_phases']['landing']['duration']
            
            if phase_elapsed > phase_duration or self.state[2] > -0.3:
                self.flight_phase = "COMPLETE"
                self.publish_actuator_motors([0.0, 0.0, 0.0, 0.0])
                self.get_logger().info("=== FLIGHT COMPLETE ===")
                return
        
        # Execute control if in active phase
        if self.flight_phase in ["TAKEOFF", "CLIMB", "HOVER", "DESCENT", "LANDING"]:
            phase_elapsed = (current_time - self.phase_start_time).nanoseconds / 1e9
            phase_config = self.config['flight_phases'].get(self.flight_phase.lower(), {})
            phase_duration = phase_config.get('duration', 10.0)
            
            # Calculate transition factor for smooth gain scheduling
            transition_factor = min(phase_elapsed / phase_duration, 1.0)
            
            # Get scheduled gains
            gains = self.get_scheduled_gains(self.flight_phase.lower(), transition_factor)
            
            # Generate setpoints
            setpoints = self.generate_setpoints(self.flight_phase, phase_elapsed)
            
            # Altitude control
            U1, alt_p, alt_i, alt_d = self.altitude_pid(setpoints['z'], gains['altitude'], dt)
            
            # Position control
            ax_des, self.x_int, pos_x_p, pos_x_i, pos_x_d = self.position_pid(
                setpoints['x'], 0, 3, self.x_int, gains['position_x'], dt)
            ay_des, self.y_int, pos_y_p, pos_y_i, pos_y_d = self.position_pid(
                setpoints['y'], 1, 4, self.y_int, gains['position_y'], dt)
            
            # Convert world frame accelerations to body frame
            c = np.cos(self.yaw_ref)
            s = np.sin(self.yaw_ref)
            ax_b = c * ax_des + s * ay_des
            ay_b = -s * ax_des + c * ay_des
            
            # Desired attitude from acceleration
            g = self.config['quadcopter']['gravity']
            theta_ref = -ax_b / g
            phi_ref = ay_b / g
            
            # Limit reference angles
            max_angle = np.radians(self.config['safety']['max_angle_ref'])
            phi_ref = np.clip(phi_ref, -max_angle, max_angle)
            theta_ref = np.clip(theta_ref, -max_angle, max_angle)
            psi_ref = setpoints['yaw']
            
            # Attitude control
            tau_phi, tau_theta, tau_psi, att_err_phi, att_err_theta, att_err_psi = \
                self.attitude_pid(phi_ref, theta_ref, psi_ref, gains, dt)
            
            # Scale torques
            SCALE_TAU_PHI = 150.0
            SCALE_TAU_THETA = 150.0
            SCALE_TAU_PSI = 100.0
            tau_phi_scaled = tau_phi * SCALE_TAU_PHI
            tau_theta_scaled = tau_theta * SCALE_TAU_THETA
            tau_psi_scaled = tau_psi * SCALE_TAU_PSI
            
            # Motor allocation
            motor_cmds = self.allocation_to_motors(U1, tau_phi_scaled, tau_theta_scaled, tau_psi_scaled)
            self.publish_actuator_motors(motor_cmds)
            
            # Log comprehensive data
            log_entry = {
                'timestamp': total_elapsed,
                'phase': self.flight_phase,
                'phase_elapsed': phase_elapsed,
                'transition_factor': transition_factor,
                
                # State
                'x': self.state[0], 'y': self.state[1], 'z': self.state[2],
                'vx': self.state[3], 'vy': self.state[4], 'vz': self.state[5],
                'roll': self.state[6], 'pitch': self.state[7], 'yaw': self.state[8],
                'p': self.state[9], 'q': self.state[10], 'r': self.state[11],
                
                # Setpoints
                'x_ref': setpoints['x'], 'y_ref': setpoints['y'], 'z_ref': setpoints['z'],
                'phi_ref': phi_ref, 'theta_ref': theta_ref, 'psi_ref': psi_ref,
                
                # Errors
                'x_err': setpoints['x'] - self.state[0],
                'y_err': setpoints['y'] - self.state[1],
                'z_err': setpoints['z'] - self.state[2],
                'phi_err': att_err_phi,
                'theta_err': att_err_theta,
                'psi_err': att_err_psi,
                
                # PID outputs
                'alt_p': alt_p, 'alt_i': alt_i, 'alt_d': alt_d,
                'pos_x_p': pos_x_p, 'pos_x_i': pos_x_i, 'pos_x_d': pos_x_d,
                'pos_y_p': pos_y_p, 'pos_y_i': pos_y_i, 'pos_y_d': pos_y_d,
                
                # Control outputs
                'U1': U1,
                'tau_phi': tau_phi_scaled, 'tau_theta': tau_theta_scaled, 'tau_psi': tau_psi_scaled,
                
                # Motor commands
                'motor_0': motor_cmds[0], 'motor_1': motor_cmds[1],
                'motor_2': motor_cmds[2], 'motor_3': motor_cmds[3],
                
                # Scheduled gains
                'alt_kp': gains['altitude']['kp'],
                'alt_ki': gains['altitude']['ki'],
                'alt_kd': gains['altitude']['kd'],
                'pos_x_kp': gains['position_x']['kp'],
                'pos_x_ki': gains['position_x']['ki'],
                'pos_x_kd': gains['position_x']['kd'],
                'pos_y_kp': gains['position_y']['kp'],
                'pos_y_ki': gains['position_y']['ki'],
                'pos_y_kd': gains['position_y']['kd'],
                'roll_kp': gains['roll_angle']['kp'],
                'roll_ki': gains['roll_angle']['ki'],
                'roll_kd': gains['roll_angle']['kd'],
                'pitch_kp': gains['pitch_angle']['kp'],
                'pitch_ki': gains['pitch_angle']['ki'],
                'pitch_kd': gains['pitch_angle']['kd'],
                'yaw_kp': gains['yaw_angle']['kp'],
                'yaw_ki': gains['yaw_angle']['ki'],
                'yaw_kd': gains['yaw_angle']['kd'],
            }
            
            self.log_data.append(log_entry)
        
        else:
            # Not in active control phase
            self.publish_actuator_motors([0.0, 0.0, 0.0, 0.0])

    def print_status(self):
        """Print current status"""
        self.get_logger().info("-" * 60)
        self.get_logger().info(f"Phase: {self.flight_phase}")
        self.get_logger().info(f"Position: x={self.state[0]:.2f}, y={self.state[1]:.2f}, z={self.state[2]:.2f}")
        self.get_logger().info(f"Attitude: roll={np.rad2deg(self.state[6]):.1f}°, pitch={np.rad2deg(self.state[7]):.1f}°, yaw={np.rad2deg(self.state[8]):.1f}°")
        self.get_logger().info(f"Logged samples: {len(self.log_data)}")

    def save_flight_data(self):
        """Save comprehensive flight log"""
        if not self.log_data:
            self.get_logger().warn("No data to save!")
            return
        
        df = pd.DataFrame(self.log_data)
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
        df.to_csv(self.log_file, index=False)
        self.get_logger().info(f"Flight data saved to {self.log_file}")
        self.get_logger().info(f"Total samples: {len(df)}")
        self.get_logger().info(f"Phases executed: {df['phase'].unique()}")


def main(args=None):
    rclpy.init(args=args)
    
    import sys
    config_file = '/home/roshogulla/ros2_ws/src/kwad/config/gains_config.yaml'
    if len(sys.argv) > 1:
        config_file = sys.argv[1]
    
    controller = GainScheduledController(config_file)
    
    try:
        rclpy.spin(controller)
    except KeyboardInterrupt:
        controller.get_logger().info("Shutting down...")
        controller.publish_actuator_motors([0.0, 0.0, 0.0, 0.0])
    finally:
        controller.save_flight_data()
        controller.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()