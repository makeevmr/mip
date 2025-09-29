import pybullet
import time
from pybullet_data import getDataPath
import numpy as np

dt = 1 / 240
max_time = 10.0
time_range = np.arange(0.0, max_time, dt)
g = 10.0
xd, zd = 0.5, 1.0
T_traj = 2.0
th0 = 0.5
EPS = 0.01


def main():
    pybullet.connect(pybullet.GUI)
    pybullet.setAdditionalSearchPath(getDataPath())
    pybullet.setGravity(0, 0, -g)
    box_id = pybullet.loadURDF("pendulum.urdf.xml", useFixedBase=True)
    pybullet.changeDynamics(box_id, 1, linearDamping=0, angularDamping=0)
    pybullet.changeDynamics(box_id, 2, linearDamping=0, angularDamping=0)
    pybullet.setJointMotorControl2(
        bodyIndex=box_id,
        jointIndex=1,
        targetPosition=th0,
        controlMode=pybullet.POSITION_CONTROL,
    )
    for _ in range(1000):
        pybullet.stepSimulation()
    pybullet.setJointMotorControl2(
        box_id, 1, pybullet.VELOCITY_CONTROL, targetVelocity=0, force=0
    )
    pos0 = pybullet.getLinkState(box_id, 4)[0]
    X0 = np.array([pos0[0], pos0[2]])
    log_x = np.zeros_like(time_range)
    log_z = np.zeros_like(time_range)
    for i, t in enumerate(time_range):
        th1, vel1 = pybullet.getJointState(box_id, 1)[0:2]
        th2, vel2 = pybullet.getJointState(box_id, 3)[0:2]
        pos = pybullet.getLinkState(box_id, 4)[0]
        log_x[i], log_z[i] = pos[0], pos[2]
        joint_positions = [th1, th2]
        joint_velocities = [vel1, vel2]
        joint_accs = [0.0, 0.0]
        jac_t, _ = pybullet.calculateJacobian(
            bodyUniqueId=box_id,
            linkIndex=4,
            localPosition=[0, 0, 0],
            objPositions=joint_positions,
            objVelocities=joint_velocities,
            objAccelerations=joint_accs,
        )
        J_lin = np.array(jac_t)[[0, 2], :]
        X = np.array([pos[0], pos[2]])
        Xd = np.array([xd, zd])
        s = 1.0
        if t < T_traj:
            s = (3.0 / T_traj**2) * t**2 - (2.0 / T_traj**3) * t**3
        Xd_curr = X0 + s * (Xd - X0)
        K_space = 100.0
        dX = Xd_curr - X
        dth = K_space * J_lin @ dX
        pybullet.setJointMotorControlArray(
            bodyIndex=box_id,
            jointIndices=[1, 3],
            controlMode=pybullet.VELOCITY_CONTROL,
            targetVelocities=dth.flatten(),
            forces=[100.0, 100.0],
        )
        pybullet.stepSimulation()
        time.sleep(dt)

    pos_final = pybullet.getLinkState(box_id, 4)[0]
    X_final = np.array([pos_final[0], pos_final[2]])
    error = np.linalg.norm(X_final - np.array([xd, zd]))
    print("Final position:", X_final)
    print("Target position:", (xd, zd))
    print("Error:", error)
    if error <= EPS:
        print("Success. Hitting a given point")
    else:
        print("Failure. There is no hit at the specified point")

    pybullet.disconnect()


if __name__ == "__main__":
    main()
