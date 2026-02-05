#!/usr/bin/env python3
"""
Residual logger (final version)

Records rows:
[q0..5, qd0..5, qref0..5, qdref0..5, tau_res0..5]

Saves to: ~/residual_dataset.csv
"""

import rclpy
from rclpy.node import Node
import numpy as np
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
import csv
import os
import time

from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy


class ResidualLogger(Node):
    def __init__(self):
        super().__init__('residual_logger')

        # QoS (CRITICAL)
        qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE
        )

        # Buffers
        self.q = None           # current q
        self.qd = None          # current qdot
        self.q_ref = None       # latest q_ref (from gait generator)
        self.q_ref_prev = None  # previous q_ref (for finite diff)
        self.qdot_ref = None    # computed qdot_ref
        self.qref_time_prev = None

        self.tau_sim = None     # sim (true) torques
        self.tau_model = None   # model torques

        # Flags
        self.got_js = False
        self.got_sim = False
        self.got_model = False
        self.got_qref = False

        # Subscriptions
        self.create_subscription(
            JointState,
            '/joint_states',
            self.js_cb,
            qos
        )

        self.create_subscription(
            Float64MultiArray,
            '/sim/joint_efforts',
            self.sim_cb,
            qos
        )

        self.create_subscription(
            Float64MultiArray,
            '/model/joint_efforts',
            self.model_cb,
            qos
        )

        # gait/ref subscriber (where walking_publisher sends commands)
        self.create_subscription(
            Float64MultiArray,
            '/forward_position_controller/commands',
            self.qref_cb,
            qos
        )

        # Timer (100 Hz)
        self.timer = self.create_timer(0.01, self.log_step)

        # Dataset buffer
        self.data = []

        self.get_logger().info("Residual logger started (will record q, qdot, q_ref, qdot_ref -> tau_res)")

    # ---------- Callbacks ----------

    def js_cb(self, msg: JointState):
        try:
            self.q = np.array(msg.position, dtype=float)
            self.qd = np.array(msg.velocity, dtype=float)
            if self.q.shape[0] != 6 or self.qd.shape[0] != 6:
                self.get_logger().error(f"JointState length != 6: q={self.q.shape}, qd={self.qd.shape}")
                return
            self.got_js = True
        except Exception as e:
            self.get_logger().error(f"js_cb error: {e}")

    def sim_cb(self, msg: Float64MultiArray):
        try:
            self.tau_sim = np.array(msg.data, dtype=float)
            if self.tau_sim.shape[0] != 6:
                self.get_logger().error(f"/sim/joint_efforts length != 6: {self.tau_sim.shape}")
                return
            self.got_sim = True
        except Exception as e:
            self.get_logger().error(f"sim_cb error: {e}")

    def model_cb(self, msg: Float64MultiArray):
        try:
            self.tau_model = np.array(msg.data, dtype=float)
            if self.tau_model.shape[0] != 6:
                self.get_logger().error(f"/model/joint_efforts length != 6: {self.tau_model.shape}")
                return
            self.got_model = True
        except Exception as e:
            self.get_logger().error(f"model_cb error: {e}")

    def qref_cb(self, msg: Float64MultiArray):
        """Receive q_ref and compute qdot_ref via finite differences with timestamps."""
        try:
            qref = np.array(msg.data, dtype=float)
            if qref.shape[0] != 6:
                self.get_logger().error(f"qref length != 6: {qref.shape}")
                return

            now = time.time()

            if self.q_ref is None:
                # first sample — set qdot_ref to zeros
                self.q_ref = qref
                self.q_ref_prev = qref.copy()
                self.qdot_ref = np.zeros(6)
                self.qref_time_prev = now
            else:
                dt = now - self.qref_time_prev if self.qref_time_prev is not None else 1e-3
                if dt <= 0:
                    dt = 1e-3
                # finite difference
                self.qdot_ref = (qref - self.q_ref_prev) / dt
                # shift previous
                self.q_ref_prev = qref.copy()
                self.q_ref = qref
                self.qref_time_prev = now

            self.got_qref = True
        except Exception as e:
            self.get_logger().error(f"qref_cb error: {e}")

    # ---------- Logging ----------

    def log_step(self):
        # Wait until all topics have been received at least once
        if not (self.got_js and self.got_sim and self.got_model and self.got_qref):
            # Optionally you can uncomment the next line for verbose startup debugging:
            # self.get_logger().info(f"Waiting... js={self.got_js}, sim={self.got_sim}, model={self.got_model}, qref={self.got_qref}")
            return

        # Sanity shapes
        try:
            if not (len(self.q) == len(self.qd) == 6 and
                    len(self.q_ref) == len(self.qdot_ref) == 6 and
                    len(self.tau_sim) == len(self.tau_model) == 6):
                self.get_logger().error("Shape mismatch in log_step; skipping sample")
                return
        except Exception as e:
            self.get_logger().error(f"shape check error: {e}")
            return

        # residual torque
        tau_res = self.tau_sim - self.tau_model

        # sample: q, qdot, q_ref, qdot_ref, tau_res
        sample = np.concatenate([
            self.q,
            self.qd,
            self.q_ref,
            self.qdot_ref,
            tau_res
        ])

        self.data.append(sample.tolist())

        # Optionally limit memory by flushing periodically — we keep in memory for now
        if len(self.data) % 500 == 0:
            self.get_logger().info(f"Logged {len(self.data)} samples so far")

    # ---------- Save on shutdown ----------

    def destroy_node(self):
        path = os.path.expanduser("~/residual_dataset.csv")

        # Header: 6 q, 6 qd, 6 qref, 6 qdref, 6 tau_res => 30 columns
        header = (
            [f"q{i}" for i in range(6)] +
            [f"qd{i}" for i in range(6)] +
            [f"qref{i}" for i in range(6)] +
            [f"qdref{i}" for i in range(6)] +
            [f"tau_res{i}" for i in range(6)]
        )

        try:
            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerows(self.data)
        except Exception as e:
            self.get_logger().error(f"Failed to write dataset: {e}")
            raise

        self.get_logger().info(
            f"Residual dataset saved to {path} ({len(self.data)} samples)"
        )

        super().destroy_node()


def main():
    rclpy.init()
    node = ResidualLogger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
