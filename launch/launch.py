#!/usr/bin/env python3

from launch import LaunchDescription
from launch.actions import ExecuteProcess, DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    
    return LaunchDescription([
        # Declare arguments
        DeclareLaunchArgument(
            'world',
            default_value='empty.world',
            description='Gazebo world file'
        ),
        
        # Start PX4 SITL
        ExecuteProcess(
            cmd=['make', 'px4_sitl', 'gazebo-classic_iris'],
            cwd='/home/user/PX4-Autopilot',  # Adjust path
            output='screen'
        ),
        
        # Start micro-XRCE-DDS agent
        ExecuteProcess(
            cmd=['MicroXRCEAgent', 'udp4', '-p', '8888'],
            output='screen'
        ),
        
        # Start quadcopter controller
        Node(
            package='quadcopter_control',
            executable='quadcopter_controller',
            name='quadcopter_controller',
            output='screen'
        ),
        
        # Start setpoint publisher (for testing)
        Node(
            package='quadcopter_control',
            executable='setpoint_publisher',
            name='setpoint_publisher',
            output='screen'
        )
    ])