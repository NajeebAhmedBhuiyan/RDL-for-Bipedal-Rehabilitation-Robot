#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from sensor_msgs.msg import JointState
import numpy as np
import time

from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from bipedalexo_control.invdyn_model import InverseDynamicsModel


class ModelTorqueNode(Node):
    def __init__(self):
        super().__init__('model_torque_node')

        qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE
        )

        self.model = InverseDynamicsModel()

        # States
        self.q = None
        self.qd = None

        # Reference
        self.q_ref = None
        self.q_ref_prev = None
        self.qdot_ref = None
        self.prev_time = None

        # Subscriptions
        self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_cb,
            qos
        )

        self.create_subscription(
            Float64MultiArray,
            '/forward_position_controller/commands',
            self.qref_cb,
            qos
        )

        # Publisher
        self.publisher_ = self.create_publisher(
            Float64MultiArray,
            '/model/joint_efforts',
            qos
        )

        self.timer = self.create_timer(0.01, self.timer_cb)

        self.get_logger().info("Model torque node started")

    # ---------------- Callbacks ----------------

    def joint_state_cb(self, msg):
        self.q = np.array(msg.position)
        self.qd = np.array(msg.velocity)

    def qref_cb(self, msg):
        qref = np.array(msg.data)
        now = time.time()

        if self.q_ref is None:
            self.q_ref = qref
            self.q_ref_prev = qref.copy()
            self.qdot_ref = np.zeros_like(qref)
            self.prev_time = now
            return

        dt = now - self.prev_time
        if dt <= 0:
            dt = 1e-3

        self.qdot_ref = (qref - self.q_ref_prev) / dt
        self.q_ref_prev = qref.copy()
        self.q_ref = qref
        self.prev_time = now

    # ---------------- Timer ----------------

    def timer_cb(self):
        if (
            self.q is None or
            self.qd is None or
            self.q_ref is None or
            self.qdot_ref is None
        ):
            return

        tau_model = self.model.compute(
            self.q,
            self.qd,
            self.q_ref,
            self.qdot_ref
        )

        msg = Float64MultiArray()
        msg.data = tau_model.tolist()
        self.publisher_.publish(msg)


def main():
    rclpy.init()
    node = ModelTorqueNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
