import numpy as np
from bipedalexo_control.bipedalexo_control.invdyn_model import InverseDynamicsModel

model = InverseDynamicsModel()

q = np.array([0.3, 0.2, -0.1, -0.3, 0.1, 0.1])
qdot = np.zeros(6)

q_ref = np.array([0.4, 0.3, 0.0, -0.4, 0.0, 0.0])
qdot_ref = np.zeros(6)

tau = model.compute(q, qdot, q_ref, qdot_ref)
print("tau_model:", tau)
