"""Two-link planar arm: inverse kinematics + computed-torque PD control."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

L1 = L2 = 0.15          # link length, m
M1 = M2 = 0.20          # point mass at each link end, kg
DT = 0.001              # s

def fk(q):
    a, b = q[0], q[0] + q[1]
    return np.array([L1*np.cos(a) + L2*np.cos(b), L1*np.sin(a) + L2*np.sin(b)])

def ik(p):
    c = np.clip((p @ p - L1**2 - L2**2) / (2*L1*L2), -1, 1)
    q2 = np.arccos(c)
    q1 = np.arctan2(p[1], p[0]) - np.arctan2(L2*np.sin(q2), L1 + L2*np.cos(q2))
    return np.array([q1, q2])

def dynamics(q, dq):
    c, s = np.cos(q[1]), np.sin(q[1])
    m11 = (M1+M2)*L1**2 + M2*L2**2 + 2*M2*L1*L2*c
    m12 = M2*L2**2 + M2*L1*L2*c
    M = np.array([[m11, m12], [m12, M2*L2**2]])
    h = M2*L1*L2*s
    return M, np.array([-h*(2*dq[0]*dq[1] + dq[1]**2), h*dq[0]**2])

def run(payload_torque=0.02, kp=400.0, kd=40.0, T=4.0):
    t = np.arange(0, T, DT)
    w = 2*np.pi/T
    target = np.stack([0.18 + 0.05*np.cos(w*t), 0.08 + 0.05*np.sin(w*t)], 1)
    qd = np.array([ik(p) for p in target])
    dqd = np.gradient(qd, DT, axis=0)
    ddqd = np.gradient(dqd, DT, axis=0)
    q, dq = qd[0].copy(), dqd[0].copy()
    path = np.empty_like(target)
    for i in range(len(t)):
        M, C = dynamics(q, dq)
        tau = M @ (ddqd[i] + kd*(dqd[i]-dq) + kp*(qd[i]-q)) + C
        ddq = np.linalg.solve(M, tau - C - payload_torque)  # unmodeled disturbance
        dq += ddq*DT
        q += dq*DT
        path[i] = fk(q)
    err = np.linalg.norm(path - target, axis=1)*1000
    return target, path, float(np.sqrt(np.mean(err**2)))

if __name__ == "__main__":
    target, path, rmse = run()
    plt.figure(figsize=(5, 5))
    plt.plot(*(target*1000).T, "k--", label="target")
    plt.plot(*(path*1000).T, label="simulated tip")
    plt.axis("equal"); plt.xlabel("x (mm)"); plt.ylabel("y (mm)"); plt.legend()
    plt.title(f"Tip path, RMSE = {rmse:.2f} mm")
    out = Path(__file__).resolve().parents[2] / "assets" / "arm.png"
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"RMSE {rmse:.3f} mm")
