import numpy as np

class InverseDynamicsModel:
    """
    Control-oriented inverse dynamics model
    tau_model = Kp*(q_ref - q) + Kd*(qdot_ref - qdot) + G(q)
    """

    def __init__(self):
        # --- Control gains (conservative, rehab-safe) ---
        self.Kp = np.array([60.0, 50.0, 20.0,
                            60.0, 50.0, 20.0])

        self.Kd = np.array([6.0, 5.0, 2.0,
                            6.0, 5.0, 2.0])

        # --- Approximate physical parameters ---
        # thigh, shank, foot (mirrored)
        self.m = np.array([1.2, 1.0, 0.2,
                           1.2, 1.0, 0.2])   # kg

        self.l = np.array([0.225, 0.225, 0.05,
                           0.225, 0.225, 0.05])  # m

        self.g = 9.81

    def gravity(self, q):
        """
        Simple gravity compensation:
        tau_g = m * g * l * sin(q)
        """
        return self.m * self.g * self.l * np.sin(q)

    def compute(self, q, qdot, q_ref, qdot_ref):
        """
        Compute model-based torque
        """
        q = np.asarray(q)
        qdot = np.asarray(qdot)
        q_ref = np.asarray(q_ref)
        qdot_ref = np.asarray(qdot_ref)

        tau_pd = self.Kp * (q_ref - q) + self.Kd * (qdot_ref - qdot)
        tau_g  = self.gravity(q)

        tau_model = tau_pd + tau_g
        return tau_model
