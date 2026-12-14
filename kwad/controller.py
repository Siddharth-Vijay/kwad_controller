#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
import matplotlib.pyplot as plt
import numpy as np
import time
import yaml
import os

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

        # For plotting logs
        self.time_log = []
        self.x_log = []
        self.y_log = []
        self.z_log = []
        self.roll_log = []
        self.pitch_log = []
        self.yaw_log = []
        self.tau_phi_log = []
        self.tau_theta_log = []
        self.tau_psi_log = []
        self.start_time = None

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

        self.target_altitude = self.config['flight']['target_altitude']
        self.x_target_position = 0.0
        self.y_target_position = 0.0
        self.yaw_ref = 0.0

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

        if (abs(self.joystick_roll) > 0.1 or abs(self.joystick_pitch) > 0.1 or
            abs(self.joystick_yaw) > 0.1 or abs(self.joystick_throttle) > 0.1):
            self.joystick_active = True
            self.flight_state = "JOYSTICK_CONTROL"
        else:
            self.joystick_active = False
            self.flight_state = "POSITION_HOLD"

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

    def altitude_pid(self, z_ref, z, vz, dt):
        """PID controller for altitude using config parameters"""
        gains = self.config['pid_controllers']['altitude']
        
        err = z_ref - z
        self.z_int += err * dt
        self.z_int = np.clip(self.z_int, -gains['integrator_limit'], gains['integrator_limit'])
        
        u_p = gains['kp'] * err
        u_i = gains['ki'] * self.z_int
        u_d = gains['kd'] * (0.0 - vz)
        
        a_des = u_p + u_i + u_d
        # Note: NED frame sign: z is negative upward; we compute total thrust U1 in N
        U1 = self.mass * (self.g - a_des)
        min_hover = 0.3 * self.mass * self.g   # 30% hover thrust floor
        max_hover = 2.0 * self.mass * self.g   # cap at ~2g
        
        U1 = float(np.clip(U1, min_hover, max_hover))
        return U1

    def position_pid_x(self, x_ref, x, vx, dt):
        """PID controller for x position, outputs desired acceleration ax_des"""
        gains = self.config['pid_controllers']['position_x']
        
        err = x_ref - x
        self.x_int += err * dt
        self.x_int = np.clip(self.x_int, -gains['integrator_limit'], gains['integrator_limit'])
        
        ax_des = gains['kp'] * err + gains['ki'] * self.x_int + gains['kd'] * (0.0 - vx)
        return ax_des

    def position_pid_y(self, y_ref, y, vy, dt):
        """PID controller for y position, outputs desired acceleration ay_des"""
        gains = self.config['pid_controllers']['position_y']
        
        err = y_ref - y
        self.y_int += err * dt
        self.y_int = np.clip(self.y_int, -gains['integrator_limit'], gains['integrator_limit'])
        
        ay_des = gains['kp'] * err + gains['ki'] * self.y_int + gains['kd'] * (0.0 - vy)
        return ay_des
    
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

        # --- ROLL ---
        err_phi = phi_ref - phi
        self.phi_int += err_phi * dt
        self.phi_int = np.clip(self.phi_int, -roll_gains['angle']['integrator_limit'], roll_gains['angle']['integrator_limit'])
        p_ref = (roll_gains['angle']['kp'] * err_phi +
                roll_gains['angle']['ki'] * self.phi_int -
                roll_gains['angle']['kd'] * p)

        rate_err_p = p_ref - p
        tau_phi = Ixx * (roll_gains['rate']['kp'] * rate_err_p)

        # --- PITCH ---
        err_theta = theta_ref - theta
        self.theta_int += err_theta * dt
        self.theta_int = np.clip(self.theta_int, -pitch_gains['angle']['integrator_limit'], pitch_gains['angle']['integrator_limit'])
        q_ref = (pitch_gains['angle']['kp'] * err_theta +
                pitch_gains['angle']['ki'] * self.theta_int -
                pitch_gains['angle']['kd'] * q)
        

        rate_err_q = q_ref - q
        tau_theta = Iyy * (pitch_gains['rate']['kp'] * rate_err_q)

        # --- YAW ---
        # err_psi = self.wrap_angle(psi_ref - psi)
        err_psi = psi_ref - psi
        self.psi_int += err_psi * dt
        self.psi_int = np.clip(self.psi_int, -yaw_gains['angle']['integrator_limit'], yaw_gains['angle']['integrator_limit'])
        r_ref = (yaw_gains['angle']['kp'] * err_psi +
                yaw_gains['angle']['ki'] * self.psi_int -
                yaw_gains['angle']['kd'] * r)

        rate_err_r = r_ref - r
        tau_psi = Izz * (yaw_gains['rate']['kp'] * rate_err_r)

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
        """Main control loop"""
        current_time = self.get_clock().now()
        
        self.publish_offboard_control_mode()

        tau_phi_test = 0.0
        tau_theta_test = 0.0
        tau_psi_test = 0.0

        if not self.odometry_received:
            self.get_logger().info("Waiting for odometry data...")
            return

        # Auto-arm and set offboard mode
        if (current_time - self.last_request).nanoseconds > 2e9:
            if not self.armed:
                self.get_logger().info("Attempting to arm vehicle...")
                self.arm_vehicle()
            elif not self.offboard_mode:
                self.get_logger().info("Attempting to set OFFBOARD mode...")
                self.set_offboard_mode()
            self.last_request = current_time

        if not self.safety_check():
            return

        # Use configured dt (best-effort); if you want exact dt, compute elapsed time
        dt = self.config['control']['dt']

        # State machine
        if self.flight_state == "IDLE":
            if self.armed and self.offboard_mode:
                self.flight_state = "TAKEOFF"
                self.takeoff_start_time = current_time
                self.get_logger().info("Starting TAKEOFF")
                
        elif self.flight_state == "TAKEOFF":
            U1 = self.altitude_pid(self.target_altitude, self.state[2], self.state[5], dt)

            phi_ref = 0.0
            theta_ref = 0.0
            psi_ref = 0.0

            tau_phi_test, tau_theta_test, tau_psi_test = self.attitude_pid(
                phi_ref, theta_ref, psi_ref,
                self.state[6], self.state[7], self.state[8],
                self.state[9], self.state[10], self.state[11], dt
            )

            motor_cmds = self.allocation_to_motors(U1, tau_phi_test, tau_theta_test, tau_psi_test)
            self.motor_values = motor_cmds
            self.publish_actuator_motors(self.motor_values)

            # Check if altitude reached
            alt_err = abs(self.state[2] - self.target_altitude)
            if alt_err < 0.15 and abs(self.state[5]) < 0.2:
                self.yaw_ref = self.state[8]  # maintain current yaw
                self.x_target_position = self.state[0]
                self.y_target_position = self.state[1]
                self.flight_state = "POSITION_HOLD"
                self.get_logger().info("Reached target altitude: switching to HOVER")

        elif self.flight_state == "POSITION_HOLD":

            U1 = self.altitude_pid(self.target_altitude, self.state[2], self.state[5], dt)

            ax_des = self.position_pid_x(self.x_target_position, self.state[0], self.state[3], dt)
            ay_des = self.position_pid_y(self.y_target_position, self.state[1], self.state[4], dt)

            a_des_world = np.array([ax_des, ay_des])

            # Rotation by -yaw_ref to go world -> body frame
            c = np.cos(self.yaw_ref)
            s = np.sin(self.yaw_ref)
            ax_b =  c * a_des_world[0] + s * a_des_world[1]
            ay_b = -s * a_des_world[0] + c * a_des_world[1]

            theta_ref = -ax_b / self.g
            phi_ref   = ay_b / self.g

            max_angle_ref = np.radians(self.config['flight']['safety']['max_angle_ref'])
            phi_ref = np.clip(phi_ref, -max_angle_ref, max_angle_ref)
            theta_ref = np.clip(theta_ref, -max_angle_ref, max_angle_ref)


            # phi_ref = np.radians(0.0)
            # theta_ref = 0.0
            psi_ref = self.yaw_ref

            tau_phi, tau_theta, tau_psi = self.attitude_pid(
                phi_ref, theta_ref, psi_ref,
                self.state[6], self.state[7], self.state[8],
                self.state[9], self.state[10], self.state[11], dt
            )
            
            # self.get_logger().info(f"Hover control: U1={U1:.2f}, tau_phi={tau_phi:.2f}, tau_theta={tau_theta:.2f}, tau_psi={tau_psi:.2f}")
            # right before allocation_to_motors
            SCALE_TAU_PHI = 150.0   # small at first; do not set huge values
            SCALE_TAU_THETA = 150.0
            SCALE_TAU_PSI = 100.0
            tau_phi_test   = tau_phi * SCALE_TAU_PHI
            tau_theta_test = tau_theta * SCALE_TAU_THETA
            tau_psi_test = tau_psi * SCALE_TAU_PSI
            motor_cmds = self.allocation_to_motors(U1, tau_phi_test, tau_theta_test, tau_psi_test)
            # self.get_logger().info(f"Hover control: U1={U1:.2f}, tau_phi={tau_phi_test:.2f}, tau_theta={tau_theta_test:.2f}, tau_psi={tau_psi_test:.2f}")

            # motor_cmds = self.allocation_to_motors(U1, tau_phi, tau_theta, tau_psi)
            self.motor_values = motor_cmds
            self.publish_actuator_motors(self.motor_values)

        elif self.flight_state == "JOYSTICK_CONTROL":
            U1 = self.altitude_pid(self.target_altitude, self.state[2], self.state[5], dt)

            self.target_altitude = self.state[2]
            self.x_target_position = self.state[0]
            self.y_target_position = self.state[1]
            self.yaw_ref = self.state[8]

            ax_des = self.position_pid_x(self.x_target_position, self.state[0], self.state[3], dt)
            ay_des = self.position_pid_y(self.y_target_position, self.state[1], self.state[4], dt)

            a_des_world = np.array([ax_des, ay_des])

            # Rotation by -yaw_ref to go world -> body frame
            c = np.cos(self.yaw_ref)
            s = np.sin(self.yaw_ref)
            ax_b =  c * a_des_world[0] + s * a_des_world[1]
            ay_b = -s * a_des_world[0] + c * a_des_world[1]

            theta_ref = -ax_b / self.g
            phi_ref   = ay_b / self.g

            max_angle_ref = np.radians(self.config['flight']['safety']['max_angle_ref'])
            phi_ref = np.clip(phi_ref, -max_angle_ref, max_angle_ref)
            theta_ref = np.clip(theta_ref, -max_angle_ref, max_angle_ref)


            # phi_ref = np.radians(0.0)
            # theta_ref = 0.0
            psi_ref = self.yaw_ref

            tau_phi, tau_theta, tau_psi = self.attitude_pid(
                phi_ref, theta_ref, psi_ref,
                self.state[6], self.state[7], self.state[8],
                self.state[9], self.state[10], self.state[11], dt
            )
            
            # self.get_logger().info(f"Hover control: U1={U1:.2f}, tau_phi={tau_phi:.2f}, tau_theta={tau_theta:.2f}, tau_psi={tau_psi:.2f}")
            # right before allocation_to_motors
            SCALE_TAU_PHI = 150.0   # small at first; do not set huge values
            SCALE_TAU_THETA = 150.0
            SCALE_TAU_PSI = 100.0
            
            tau_phi_test   = tau_phi * SCALE_TAU_PHI + self.joystick_roll * self.config['joystick']['roll_sensitivity']
            tau_theta_test = tau_theta * SCALE_TAU_THETA + self.joystick_pitch * self.config['joystick']['pitch_sensitivity']
            tau_psi_test = tau_psi * SCALE_TAU_PSI + self.joystick_yaw * self.config['joystick']['yaw_sensitivity']
            U1 += self.joystick_throttle * self.config['joystick']['altitude_sensitivity'] * self.mass * self.g  # adjust thrust by +/-10% max
            motor_cmds = self.allocation_to_motors(U1, tau_phi_test, tau_theta_test, tau_psi_test)
            # self.get_logger().info(f"Hover control: U1={U1:.2f}, tau_phi={tau_phi_test:.2f}, tau_theta={tau_theta_test:.2f}, tau_psi={tau_psi_test:.2f}")

            # motor_cmds = self.allocation_to_motors(U1, tau_phi, tau_theta, tau_psi)
            self.motor_values = motor_cmds
            self.publish_actuator_motors(self.motor_values)
        else:
            self.motor_values = [0.0, 0.0, 0.0, 0.0]
            self.publish_actuator_motors(self.motor_values)

        # Initialize start time
        if self.start_time is None:
            self.start_time = current_time

        elapsed = (current_time - self.start_time).nanoseconds / 1e9

        # Log states for plotting
        self.time_log.append(elapsed)
        self.x_log.append(self.state[0])
        self.y_log.append(self.state[1])
        self.z_log.append(self.state[2])
        self.roll_log.append(self.state[6])
        self.pitch_log.append(self.state[7])
        self.yaw_log.append(self.state[8])

        self.tau_phi_log.append(tau_phi_test)
        self.tau_theta_log.append(tau_theta_test)
        self.tau_psi_log.append(tau_psi_test)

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
        
        # Print current PID gains
        alt_gains = self.config['pid_controllers']['altitude']
        pos_x_gains = self.config['pid_controllers']['position_x']
        pos_y_gains = self.config['pid_controllers']['position_y']
        roll_gains = self.config['pid_controllers']['roll']['angle']
        pitch_gains = self.config['pid_controllers']['pitch']['angle']
        
        self.get_logger().info("Current PID Gains:")
        self.get_logger().info(f"  Altitude - P:{alt_gains['kp']:.2f}, I:{alt_gains['ki']:.2f}, D:{alt_gains['kd']:.2f}")
        self.get_logger().info(f"  Position X - P:{pos_x_gains['kp']:.2f}, I:{pos_x_gains['ki']:.2f}, D:{pos_x_gains['kd']:.2f}")
        self.get_logger().info(f"  Position Y - P:{pos_y_gains['kp']:.2f}, I:{pos_y_gains['ki']:.2f}, D:{pos_y_gains['kd']:.2f}")
        self.get_logger().info(f"  Roll     - P:{roll_gains['kp']:.2f}, I:{roll_gains['ki']:.2f}, D:{roll_gains['kd']:.2f}")
        self.get_logger().info(f"  Pitch    - P:{pitch_gains['kp']:.2f}, I:{pitch_gains['ki']:.2f}, D:{pitch_gains['kd']:.2f}")
        self.get_logger().info("-" * 50)

    def plot_states(self):
        """Plot position (x,y,z) and orientation (roll, pitch, yaw) vs. time."""
        if not self.time_log:
            print("No data to plot.")
            return

        plt.figure(figsize=(12, 9))

        # Position
        plt.subplot(3, 1, 1)
        plt.plot(self.time_log, self.x_log, label="x (m)")
        plt.plot(self.time_log, self.y_log, label="y (m)")
        plt.plot(self.time_log, self.z_log, label="z (m)")
        plt.title("Position vs Time")
        plt.xlabel("Time (s)")
        plt.ylabel("Position (m)")
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Orientation
        plt.subplot(3, 1, 2)
        plt.plot(self.time_log, self.roll_log, label="roll (rad)")
        plt.plot(self.time_log, self.pitch_log, label="pitch (rad)")
        plt.plot(self.time_log, self.yaw_log, label="yaw (rad)")
        plt.title("Orientation vs Time")
        plt.xlabel("Time (s)")
        plt.ylabel("Angle (rad)")
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Torque values
        plt.subplot(3, 1, 3)
        plt.plot(self.time_log, self.tau_phi_log, label="tau_phi (N·m)")
        plt.plot(self.time_log, self.tau_theta_log, label="tau_theta (N·m)")
        plt.plot(self.time_log, self.tau_psi_log, label="tau_psi (N·m)")
        plt.title("Torque vs Time")
        plt.xlabel("Time (s)")
        plt.ylabel("Torque (N·m)")
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()



def main(args=None):
    rclpy.init(args=args)

    # Allow passing config file as command line argument
    import sys
    config_file = '/home/roshogulla/ros2_ws/src/kwad/config/config.yaml'
    if len(sys.argv) > 1:
        config_file = sys.argv[1]

    controller = PIDQuadcopterController(config_file)

    try:
        rclpy.spin(controller)
    except KeyboardInterrupt:
        controller.get_logger().info("Shutting down...")
        controller.publish_actuator_motors([0.0, 0.0, 0.0, 0.0])
    finally:
        controller.destroy_node()
        controller.plot_states()
        rclpy.shutdown()


if __name__ == '__main__':
    main()