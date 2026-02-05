#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
import math
import matplotlib.pyplot as plt

class GaitPlotter(Node):
    def __init__(self):
        super().__init__('gait_plotter')

        # Gait parameters
        self.hip_amplitude = math.radians(30)
        self.knee_amplitude = math.radians(25)
        self.ankle_amplitude = math.radians(10)
        self.frequency = 0.25  # Hz
        self.phase_offset = math.pi  # 180° phase shift

        # Logging
        self.duration = 10.0  # seconds
        self.dt = 0.05  # timestep
        self.timestamps = []
        self.joint_data = {
            'right_hip': [],
            'right_knee': [],
            'right_ankle': [],
            'left_hip': [],
            'left_knee': [],
            'left_ankle': []
        }

        self.simulate()

    def simulate(self):
        t = 0.0
        omega = 2 * math.pi * self.frequency

        while t <= self.duration:
            self.timestamps.append(t)

            rh = self.hip_amplitude * math.sin(omega * t)
            rk = self.knee_amplitude * (math.sin(omega * t) > 0) * math.sin(omega * t) ** 2
            ra = -self.ankle_amplitude * math.sin(omega * t)

            lh = self.hip_amplitude * math.sin(omega * t + self.phase_offset)
            lk = self.knee_amplitude * (math.sin(omega * t + self.phase_offset) > 0) * math.sin(omega * t + self.phase_offset) ** 2
            la = -self.ankle_amplitude * math.sin(omega * t + self.phase_offset)

            self.joint_data['right_hip'].append(rh)
            self.joint_data['right_knee'].append(rk)
            self.joint_data['right_ankle'].append(ra)
            self.joint_data['left_hip'].append(lh)
            self.joint_data['left_knee'].append(lk)
            self.joint_data['left_ankle'].append(la)

            t += self.dt

        self.plot()

    def plot(self):
        plt.figure(figsize=(10, 6))
        for joint, values in self.joint_data.items():
            plt.plot(self.timestamps, values, label=joint)

        plt.title("Simulated Gait Cycles for Bipedal Robot")
        plt.xlabel("Time (s)")
        plt.ylabel("Joint Position (radians)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("gait_cycles.png")
        print("✅ Gait plot saved as 'gait_cycles.png'")

def main(args=None):
    rclpy.init(args=args)
    node = GaitPlotter()
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
