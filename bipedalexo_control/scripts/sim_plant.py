#!/usr/bin/env python3
"""
sim_plant.py -- numerical joint-level plant for RViz-only simulation

Publishes:
 - /joint_states (sensor_msgs/JointState)
 - /sim/joint_efforts (std_msgs/Float64MultiArray)

Subscribes:
 - /forward_position_controller/commands (std_msgs/Float64MultiArray)
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from std_msgs.msg import Float64MultiArray
from sensor_msgs.msg import JointState
import numpy as np
import time
import csv
import os

class SimPlant(Node):
    def __init__(self):
        super().__init__('sim_plant')

        # default joint names (must match your URDF)
        default_joint_names = [
            'right_hip_joint', 'right_knee_joint', 'right_ankle_joint',
            'left_hip_joint', 'left_knee_joint', 'left_ankle_joint'
        ]
        self.declare_parameter('joint_names', default_joint_names)
        self.joint_names = list(self.get_parameter('joint_names').value)

        # simulation params
        self.declare_parameter('publish_rate', 100)
        self.publish_rate = float(self.get_parameter('publish_rate').value)
        self.dt = 1.0 / float(self.publish_rate)

        # dynamics params (defaults are conservative)
        default_J = [0.5, 0.3, 0.05, 0.5, 0.3, 0.05]
        self.declare_parameter('J', default_J)
        J_val = self.get_parameter('J').value
        self.J = np.array(J_val, dtype=float)

        default_B = [1.0, 1.0, 0.5, 1.0, 1.0, 0.5]
        self.declare_parameter('B', default_B)
        B_val = self.get_parameter('B').value
        self.B = np.array(B_val, dtype=float)

        # PD gains for computing torque command from q_ref
        self.declare_parameter('Kp', 200.0)
        kp_val = self.get_parameter('Kp').value
        if isinstance(kp_val, (int, float)):
            self.Kp = np.ones(len(self.joint_names)) * float(kp_val)
        else:
            self.Kp = np.array(kp_val, dtype=float)

        self.declare_parameter('Kd', 10.0)
        kd_val = self.get_parameter('Kd').value
        if isinstance(kd_val, (int, float)):
            self.Kd = np.ones(len(self.joint_names)) * float(kd_val)
        else:
            self.Kd = np.array(kd_val, dtype=float)

        # actuator bandwidth (Hz)
        self.declare_parameter('actuator_bandwidth', 30.0)
        ab_val = self.get_parameter('actuator_bandwidth').value
        if isinstance(ab_val, (int, float)):
            self.actuator_bandwidth = np.ones(len(self.joint_names)) * float(ab_val)
        else:
            self.actuator_bandwidth = np.array(ab_val, dtype=float)

        # disturbance params
        self.declare_parameter('tau_ext_noise_std', 0.05)
        self.tau_ext_noise_std = float(self.get_parameter('tau_ext_noise_std').value)

        self.declare_parameter('impulse_prob', 0.01)
        self.impulse_prob = float(self.get_parameter('impulse_prob').value)

        self.declare_parameter('impulse_magnitude', 5.0)
        self.impulse_magnitude = float(self.get_parameter('impulse_magnitude').value)

        self.declare_parameter('seed', 0)
        seed = int(self.get_parameter('seed').value)
        np.random.seed(seed)

        # state
        n = len(self.joint_names)
        self.q = np.zeros(n, dtype=float)
        self.qdot = np.zeros(n, dtype=float)
        self.tau_act = np.zeros(n, dtype=float)   # actuator torque internal state
        self.q_ref = np.zeros(n, dtype=float)
        self.qdot_ref = np.zeros(n, dtype=float)

        # message pubs / subs
        qos = QoSProfile(depth=10)
        self.pub_js = self.create_publisher(JointState, '/joint_states', qos)
        self.pub_tau = self.create_publisher(Float64MultiArray, '/sim/joint_efforts', qos)
        self.sub_ref = self.create_subscription(Float64MultiArray, '/forward_position_controller/commands', self.ref_cb, qos)

        # logging (optional)
        self.log_dir = os.path.join(os.getcwd(), 'sim_logs')
        os.makedirs(self.log_dir, exist_ok=True)
        self.csv_path = os.path.join(self.log_dir, f'sim_plant_log_{int(time.time())}.csv')
        self._open_csv()

        # start timer
        self.timer = self.create_timer(self.dt, self.timer_cb)

        self.get_logger().info(f"sim_plant started: publish_rate={self.publish_rate}Hz, dt={self.dt}s")
        self.get_logger().info(f"joint_names: {self.joint_names}")

    def _open_csv(self):
        try:
            self.csv_file = open(self.csv_path, 'w', newline='')
            self.csv_writer = csv.writer(self.csv_file)
            header = ['t'] + [f'q_{j}' for j in range(len(self.joint_names))] + \
                     [f'qd_{j}' for j in range(len(self.joint_names))] + \
                     [f'tau_{j}' for j in range(len(self.joint_names))] + \
                     [f'qref_{j}' for j in range(len(self.joint_names))]
            self.csv_writer.writerow(header)
            self.csv_file.flush()
        except Exception as e:
            self.get_logger().warn(f"Could not open csv log: {e}")
            self.csv_file = None
            self.csv_writer = None

    def ref_cb(self, msg: Float64MultiArray):
        data = np.array(msg.data, dtype=float)
        n = len(self.joint_names)
        if data.size < n:
            return
        self.q_ref = data[:n]
        # qdot_ref left as zeros (walking_publisher does not publish velocities)

    def timer_cb(self):
        # compute tau_cmd (PD)
        tau_cmd = self.Kp * (self.q_ref - self.q) + self.Kd * (self.qdot_ref - self.qdot)

        # actuator first-order (band-limited)
        alpha = np.minimum(1.0, self.dt * self.actuator_bandwidth)
        if np.ndim(alpha) == 0:
            alpha = np.ones_like(self.tau_act) * alpha
        self.tau_act += alpha * (tau_cmd - self.tau_act)

        # external disturbance: Gaussian noise + occasional impulse
        noise = np.random.randn(len(self.joint_names)) * self.tau_ext_noise_std
        impulse = np.zeros(len(self.joint_names))
        if np.random.rand() < self.impulse_prob:
            impulse = (np.random.randn(len(self.joint_names)) * self.impulse_magnitude)
            self.get_logger().info(f"Applying impulse disturbance: {impulse}")

        tau_ext = noise + impulse

        # joint dynamics: J qdd + B qdot = tau_act + tau_ext
        qdd = (self.tau_act + tau_ext - self.B * self.qdot) / self.J

        # semi-implicit Euler integration
        self.qdot = self.qdot + qdd * self.dt
        self.q = self.q + self.qdot * self.dt

        # compose tau_true
        tau_true = self.tau_act + tau_ext

        # publish joint_states
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = list(self.joint_names)
        js.position = list(self.q)
        js.velocity = list(self.qdot)
        js.effort = list(tau_true)
        self.pub_js.publish(js)

        # publish sim joint efforts separately
        tau_msg = Float64MultiArray()
        tau_msg.data = list(tau_true)
        self.pub_tau.publish(tau_msg)

        # log row
        if self.csv_writer:
            row = [self.get_clock().now().nanoseconds/1e9] + \
                  list(self.q) + list(self.qdot) + list(tau_true) + list(self.q_ref)
            try:
                self.csv_writer.writerow(row)
                if self.csv_file:
                    self.csv_file.flush()
            except Exception:
                pass

    def destroy_node(self):
        try:
            if self.csv_file:
                self.csv_file.close()
        except Exception:
            pass
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = SimPlant()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
