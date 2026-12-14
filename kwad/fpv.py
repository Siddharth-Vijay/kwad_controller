#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
import matplotlib.pyplot as plt
import numpy as np
import time
import yaml
import os
import pandas as pd

# PX4 message imports
from px4_msgs.msg import (
    ActuatorMotors,
    OffboardControlMode,
    VehicleCommand,
    VehicleControlMode,
    VehicleOdometry,
    JoystickInput
)


class PIDQuadcopterController(Node):
    """
    ROS2 Node for PID-based attitude control with PID altitude for takeoff and hover.
    Loads parameters from YAML configuration file.

    State vector stored in self.state: [x, y, z, vx, vy, vz, phi, theta, psi, p, q, r]
    """

    def __init__(self, config_file='pid_config.yaml'):
        super().__init__('pid_quadcopter_controller')

        # Load configuration from YAML file
        self.config_file = config_file
        self.load_config()

        # Configure QoS profile for PX4 communication
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Publishers
        self.actuator_motors_pub = self.create_publisher(
            ActuatorMotors,
            '/fmu/in/actuator_motors',
            qos_profile
        )

        self.offboard_control_mode_pub = self.create_publisher(
            OffboardControlMode,
            '/fmu/in/offboard_control_mode',
            qos_profile
        )

        self.vehicle_command_pub = self.create_publisher(
            VehicleCommand,
            '/fmu/in/vehicle_command',
            qos_profile
        )

        # Subscribers for state feedback
        self.vehicle_control_mode_sub = self.create_subscription(
            VehicleControlMode,
            '/fmu/out/vehicle_control_mode',
            self.vehicle_control_mode_callback,
            qos_profile
        )

        # Single subscription for all sensor data
        self.vehicle_odometry_sub = self.create_subscription(
            VehicleOdometry,
            '/fmu/out/vehicle_odometry',
            self.vehicle_odometry_callback,
            qos_profile
        )

        self.joystick_sub = self.create_subscription(
            JoystickInput,
            '/fmu/in/joystick_input',
            self.joystick_callback,
            qos_profile
        )

        # Joystick commands (normalized -1 to 1)
        self.joystick_roll = 0.0
        self.joystick_pitch = 0.0
        self.joystick_yaw = 0.0
        self.joystick_throttle = 0.0

        # State variables (12-state model)
        self.state = np.zeros(12)  # [x, y, z, vx, vy, vz, phi, theta, psi, p, q, r]
        self.motor_values = [0.0, 0.0, 0.0, 0.0]  # Motor commands (0..1)

        # Control variables
        self.armed = False
        self.offboard_mode = False

        # Initialize PID integrators
        self.z_int = 0.0
        self.phi_int = 0.0
        self.theta_int = 0.0
        self.psi_int = 0.0
        self.x_int = 0.0
        self.y_int = 0.0

        # Timing
        self.last_request = self.get_clock().now()

        # Create timers
        self.control_timer = self.create_timer(self.config['control']['dt'], self.control_loop)
        self.status_timer = self.create_timer(self.config['control']['status_update_rate'], self.print_status)

        # Flight state machine
        self.flight_state = "IDLE"  # IDLE, TAKEOFF, HOVER
        self.takeoff_start_time = None

        # Data validity flag
        self.odometry_received = False

        self.get_logger().info(f"PID Quadcopter Controller initialized with config: {config_file}")

    def load_config(self):
        """Load configuration from YAML file"""
        try:
            with open(self.config_file, 'r') as file:
                self.config = yaml.safe_load(file)
            self.get_logger().info(f"Configuration loaded from {self.config_file}")
        except FileNotFoundError:
            self.get_logger().error(f"Configuration file {self.config_file} not found!")
            # Use default values as fallback
            self.config = self.get_default_config()
        except yaml.YAMLError as e:
            self.get_logger().error(f"Error parsing YAML file: {e}")
            self.config = self.get_default_config()

    def get_default_config(self):
        """Return default configuration if YAML file is not available"""
        return {
            'quadcopter': {
                'mass': 1.5, 'gravity': 9.81, 'arm_length': 0.25,
                'inertia': {'Ixx': 0.029, 'Iyy': 0.029, 'Izz': 0.055}
            },
            'motors': {
                'k_thrust': 8.54858e-06, 'k_torque': 0.016, 'max_motor_speed': 838
            },
            'flight': {
                'target_altitude': -5.0,
                'target_position': {'x': 0.0, 'y': 0.0},
                'takeoff_duration': 8.0,
                'safety': {'max_roll_angle': 45.0, 'max_pitch_angle': 45.0, 'max_angle_ref': 20.0}
            },
            'control': {'dt': 0.02, 'status_update_rate': 1.0},
            'pid_controllers': {
                'altitude': {'kp': 12.0, 'ki': 0.5, 'kd': 6.0, 'integrator_limit': 5.0},
                'position_x': {'kp': 1.5, 'ki': 0.05, 'kd': 2.5, 'integrator_limit': 0.5},
                'position_y': {'kp': 1.5, 'ki': 0.05, 'kd': 2.5, 'integrator_limit': 0.5},
                'roll': {
                    'angle': {'kp': 6.0, 'ki': 0.0, 'kd': 0.0, 'integrator_limit': 0.5},
                    'rate': {'kp': 0.08}
                },
                'pitch': {
                    'angle': {'kp': 6.0, 'ki': 0.0, 'kd': 0.0, 'integrator_limit': 0.5},
                    'rate': {'kp': 0.08}
                },
                'yaw': {
                    'angle': {'kp': 0.0, 'ki': 0.0, 'kd': 0.0, 'integrator_limit': 0.5},
                    'rate': {'kp': 0.0}
                }
            }
        }

    def reload_config(self):
        """Reload configuration from YAML file (useful for runtime parameter updates)"""
        old_config = self.config.copy()
        self.load_config()
        
        # Reset integrators if gains changed significantly
        pid_params = ['altitude', 'roll', 'pitch', 'yaw', 'position_x', 'position_y']
        for param in pid_params:
            if param in ['roll', 'pitch', 'yaw']:
                old_gains = old_config['pid_controllers'][param]['angle']
                new_gains = self.config['pid_controllers'][param]['angle']
            else:
                old_gains = old_config['pid_controllers'][param]
                new_gains = self.config['pid_controllers'][param]
            
            # Reset integrator if kp or ki changed by more than 20%
            if (abs(new_gains['kp'] - old_gains['kp']) / old_gains['kp'] > 0.2 or
                abs(new_gains['ki'] - old_gains['ki']) / max(old_gains['ki'], 0.001) > 0.2):
                if param == 'altitude':
                    self.z_int = 0.0
                elif param == 'roll':
                    self.phi_int = 0.0
                elif param == 'pitch':
                    self.theta_int = 0.0
                elif param == 'yaw':
                    self.psi_int = 0.0
                elif param == 'position_x':
                    self.x_int = 0.0
                elif param == 'position_y':
                    self.y_int = 0.0
                    
        self.get_logger().info("Configuration reloaded")

    @property
    def mass(self):
        return self.config['quadcopter']['mass']
    
    @property
    def g(self):
        return self.config['quadcopter']['gravity']
    
    @property
    def L(self):
        return self.config['quadcopter']['arm_length']
    
    @property
    def k_thrust(self):
        return self.config['motors']['k_thrust']
    
    @property
    def k_torque(self):
        return self.config['motors']['k_torque']
    
    @property
    def max_motor_speed(self):
        return self.config['motors']['max_motor_speed']
    
    @property
    def target_altitude(self):
        return self.config['flight']['target_altitude']

    def vehicle_control_mode_callback(self, msg):
        """Callback to monitor vehicle control mode"""
        self.armed = msg.flag_armed
        self.offboard_mode = msg.flag_control_offboard_enabled

    def vehicle_odometry_callback(self, msg):
        """
        Single callback to update all state information from vehicle odometry
        """
        # Update position (NED frame)
        self.state[0] = msg.position[0]  # x position
        self.state[1] = msg.position[1]  # y position
        self.state[2] = msg.position[2]  # z position (NED: negative = up)
        
        # Update velocity (NED frame)
        self.state[3] = msg.velocity[0]  # x velocity
        self.state[4] = msg.velocity[1]  # y velocity
        self.state[5] = msg.velocity[2]  # z velocity
        
        # Convert quaternion to Euler angles
        # PX4 uses w, x, y, z order for quaternions
        w, x, y, z = msg.q[0], msg.q[1], msg.q[2], msg.q[3]
        
        # Normalize quaternion to avoid numerical issues
        norm = np.sqrt(w*w + x*x + y*y + z*z)
        if norm > 0:
            w, x, y, z = w/norm, x/norm, y/norm, z/norm
        else:
            # Default to identity quaternion if invalid
            w, x, y, z = 1.0, 0.0, 0.0, 0.0
        
        # Convert to Euler angles using aerospace/NED convention
        # Roll (phi) - rotation around x-axis
        sin_r = 2.0 * (w * x + y * z)
        cos_r = 1.0 - 2.0 * (x * x + y * y)
        self.state[6] = np.arctan2(sin_r, cos_r)
        
        # Pitch (theta) - rotation around y-axis  
        sin_p = 2.0 * (w * y - z * x)
        # Clamp to avoid numerical issues at singularities
        sin_p = np.clip(sin_p, -1.0, 1.0)
        self.state[7] = np.arcsin(sin_p)
        
        # Yaw (psi) - rotation around z-axis
        sin_y = 2.0 * (w * z + x * y)
        cos_y = 1.0 - 2.0 * (y * y + z * z)
        self.state[8] = np.arctan2(sin_y, cos_y)

        # Update angular velocities (body frame)
        self.state[9] = msg.angular_velocity[0]   # roll rate (p)
        self.state[10] = msg.angular_velocity[1]  # pitch rate (q)
        self.state[11] = msg.angular_velocity[2]  # yaw rate (r)

        # Mark that we've received valid odometry data
        self.odometry_received = True

    def joystick_callback(self, msg):
        """Callback to receive joystick commands"""
        self.joystick_roll = msg.roll
        self.joystick_pitch = msg.pitch
        self.joystick_yaw = msg.yaw
        self.joystick_throttle = msg.throttle

    def arm_vehicle(self):
        """Send arm command to vehicle"""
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
        """Publish individual motor commands (expects 4 values normalized 0..1)"""
        msg = ActuatorMotors()
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)

        msg.control = [0.0] * 12
        msg.control[0] = float(motor_values[0])
        msg.control[1] = float(motor_values[1])
        msg.control[2] = float(motor_values[2])
        msg.control[3] = float(motor_values[3])

        msg.reversible_flags = 0
        self.actuator_motors_pub.publish(msg)
    
    def wrap_angle(self, angle):
        return (angle + np.pi) % (2 * np.pi) - np.pi


    def attitude_pid(self, phi_ref, theta_ref, psi_ref,
                 phi, theta, psi, p, q, r, dt):

        roll_gains  = self.config['pid_controllers']['roll']
        pitch_gains = self.config['pid_controllers']['pitch']
        yaw_gains   = self.config['pid_controllers']['yaw']

        Ixx = self.config['quadcopter']['inertia']['Ixx']
        Iyy = self.config['quadcopter']['inertia']['Iyy']
        Izz = self.config['quadcopter']['inertia']['Izz']

        # -------------------------
        # 1) ANGLE LOOP (outer)
        # -------------------------
        # Roll
        err_phi = phi_ref - phi
        self.phi_int += err_phi * dt
        self.phi_int = np.clip(self.phi_int,
                            -roll_gains['angle']['integrator_limit'],
                            roll_gains['angle']['integrator_limit'])
        p_ref = (roll_gains['angle']['kp'] * err_phi +
                roll_gains['angle']['ki'] * self.phi_int)

        # Pitch
        err_theta = theta_ref - theta
        self.theta_int += err_theta * dt
        self.theta_int = np.clip(self.theta_int,
                                -pitch_gains['angle']['integrator_limit'],
                                pitch_gains['angle']['integrator_limit'])
        q_ref = (pitch_gains['angle']['kp'] * err_theta +
                pitch_gains['angle']['ki'] * self.theta_int)

        # Yaw
        err_psi = self.wrap_angle(psi_ref - psi)
        self.psi_int += err_psi * dt
        self.psi_int = np.clip(self.psi_int,
                            -yaw_gains['angle']['integrator_limit'],
                            yaw_gains['angle']['integrator_limit'])
        r_ref = (yaw_gains['angle']['kp'] * err_psi +
                yaw_gains['angle']['ki'] * self.psi_int)

        # -------------------------
        # 2) RATE LOOP (inner)
        # -------------------------
        # Roll torque
        err_p = p_ref - p
        tau_phi = Ixx * roll_gains['rate']['kp'] * err_p

        # Pitch torque
        err_q = q_ref - q
        tau_theta = Iyy * pitch_gains['rate']['kp'] * err_q

        # Yaw torque
        err_r = r_ref - r
        tau_psi = Izz * yaw_gains['rate']['kp'] * err_r

        return float(tau_phi), float(tau_theta), float(tau_psi)

    def allocation_to_motors(self, U1, tau_phi, tau_theta, tau_psi=0.0):
        """Map total thrust + torques to per-motor thrusts"""
        s = self.L / np.sqrt(2.0)
        k = self.k_torque

        M = np.array([
            [1.0,  1.0,  1.0,  1.0],
            [-s,  s,  s,   -s],
            [s,   -s,  s,   -s],
            [k,  k,   -k,   -k]
        ])

        desired = np.array([U1, tau_phi, tau_theta, tau_psi])

        try:
            f = np.linalg.solve(M, desired)
        except np.linalg.LinAlgError:
            f = np.linalg.pinv(M) @ desired

        achieved = M @ f
        # yaw_error = achieved[3]  # actual τψ
        # if abs(yaw_error) > 1e-6:
        #     # distribute correction equally: subtract same drag torque from CW vs CCW
        #     correction = yaw_error / (4 * k)
        #     # Motors [0,1] spin CW (negative yaw), [2,3] spin CCW (positive yaw)
        #     f[0] += correction
        #     f[1] += correction
        #     f[2] -= correction
        #     f[3] -= correction
        f = np.clip(f, 0.0, None)

        # convert to normalized motor commands
        omega = np.sqrt(np.clip(f / self.k_thrust, 0.0, self.max_motor_speed**2))
        motor_cmds = omega / self.max_motor_speed
        return np.clip(motor_cmds, 0.0, 1.0).tolist()
    
    def safety_check(self):
        """Emergency shutoff if roll/pitch angle too large"""
        safety_config = self.config['flight']['safety']
        roll_deg = np.degrees(self.state[6])
        pitch_deg = np.degrees(self.state[7])

        if (abs(roll_deg) > safety_config['max_roll_angle'] or 
            abs(pitch_deg) > safety_config['max_pitch_angle']):
            self.get_logger().error(
                f"!!! SAFETY TRIGGERED !!! Roll={roll_deg:.1f} Pitch={pitch_deg:.1f}"
            )
            self.publish_actuator_motors([0.0, 0.0, 0.0, 0.0])
            self.flight_state = "EMERGENCY"
            return False
        return True

    def control_loop(self):
        current_time = self.get_clock().now()
        self.publish_offboard_control_mode()

        if not self.odometry_received:
            return

        # Auto-arm + offboard
        if (current_time - self.last_request).nanoseconds > 2e9:
            if not self.armed:
                self.arm_vehicle()
            elif not self.offboard_mode:
                self.set_offboard_mode()
            self.last_request = current_time

        if not self.safety_check():
            return

        dt = self.config['control']['dt']

        # ===== FPV MODE =====

        # --- throttle mapping ---
        hover_thrust = self.mass * self.g
        throttle_gain = 1.0 * self.mass * self.g
        U1 = hover_thrust + self.joystick_throttle * throttle_gain
        U1 = float(np.clip(U1, 0.2*hover_thrust, 2.0*hover_thrust))

        # --- joystick to attitude ---
        max_angle = np.radians(30.0)
        max_yaw_rate = 2.0  # rad/s

        phi_ref = self.joystick_roll * max_angle
        theta_ref = self.joystick_pitch * max_angle
        psi_ref = self.state[8] + self.joystick_yaw * max_yaw_rate * dt

        # --- run attitude PID ---
        tau_phi, tau_theta, tau_psi = self.attitude_pid(
            phi_ref, theta_ref, psi_ref,
            self.state[6], self.state[7], self.state[8],
            self.state[9], self.state[10], self.state[11], dt
        )

        # --- motor allocation ---
        motor_cmds = self.allocation_to_motors(U1, tau_phi, tau_theta, tau_psi)
        self.motor_values = motor_cmds
        self.publish_actuator_motors(self.motor_values)


    def print_status(self):
        """Print current status"""
        self.get_logger().info("-" * 50)
        self.get_logger().info("               Flight Status               ")
        self.get_logger().info("-" * 50)
        self.get_logger().info(f"Flight State: {self.flight_state}")
        self.get_logger().info(f"Armed: {self.armed}")
        self.get_logger().info(f"Offboard Mode: {self.offboard_mode}")
        self.get_logger().info(f"Config File: {self.config_file}")
        self.get_logger().info("-" * 50)
        self.get_logger().info("Current State:")
        self.get_logger().info(
            f"  Position:  x={self.state[0]:<7.2f}m, y={self.state[1]:<7.2f}m, z={self.state[2]:<7.2f}m"
        )
        self.get_logger().info(
            f"  Velocity:  vx={self.state[3]:<7.2f}m/s, vy={self.state[4]:<7.2f}m/s, vz={self.state[5]:<7.2f}m/s"
        )
        self.get_logger().info(
            f"  Attitude:  Roll = {np.rad2deg(self.state[6]):<6.1f}deg, Pitch = {np.rad2deg(self.state[7]):<6.1f}deg, Yaw = {np.rad2deg(self.state[8]):<6.1f}deg"
        )
        self.get_logger().info(
            f"  Ang. Rate: p={self.state[9]:<7.2f}rad/s, q={self.state[10]:<7.2f}rad/s, r={self.state[11]:<7.2f}rad/s"
        )
        self.get_logger().info(f"  Motor cmds: {['{:.3f}'.format(m) for m in self.motor_values]}")


def main(args=None):
    rclpy.init(args=args)

    # Allow passing config file as command line argument
    import sys
    config_file = '/home/roshogulla/ros2_ws/src/kwad/config/simple_config.yaml'
    if len(sys.argv) > 1:
        config_file = sys.argv[1]

    controller = PIDQuadcopterController(config_file)

    try:
        rclpy.spin(controller)
    except KeyboardInterrupt:
        controller.get_logger().info("Shutting down...")
        controller.publish_actuator_motors([0.0, 0.0, 0.0, 0.0])
    finally:
        controller.save_flight_data()
        controller.destroy_node()
        controller.plot_states()
        rclpy.shutdown()


if __name__ == '__main__':
    main()