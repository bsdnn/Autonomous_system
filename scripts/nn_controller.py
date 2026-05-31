#!/usr/bin/env python3
"""
NN Controller node.

Uses a feedforward DNN (trained via imitation learning from an MPC expert)
to drive the TurtleBot3 toward waypoints.

Input features : [x, y, theta, goal_x, goal_y]  (all in /map frame)
Output          : [v, w]  linear / angular velocity

Subscribes  : /reference_pose  (geometry_msgs/Pose2D) — current target
Publishes   : /cmd_vel          (geometry_msgs/Twist)
Pose source : TF  map → base_footprint  (falls back to base_link)
"""

import os
import sys
import rospy
import numpy as np
import h5py
import tf
from geometry_msgs.msg import Twist, Pose2D
from tf.transformations import euler_from_quaternion

# Path to the trained weights (relative to this script's package share)
_PKG_DIR     = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
WEIGHTS_PATH = os.path.join(_PKG_DIR, 'models', 'trained_model_weights.h5')

GOAL_THRESH = 0.20   # m  — stop publishing when within this distance
V_MAX       = 0.26   # m/s
W_MAX       = 1.82   # rad/s


# ── Pure-numpy neural network ─────────────────────────────────────────────────

class NumpyNN:
    """Load and run a fully-connected ReLU network from an HDF5 weight file."""

    def __init__(self, path):
        path = os.path.abspath(path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"NN weights not found: {path}")
        self.layers = []
        with h5py.File(path, 'r') as f:
            i = 1
            while f'W{i}' in f:
                W = np.array(f[f'W{i}'], dtype=np.float64)
                b = np.array(f[f'b{i}'], dtype=np.float64)
                self.layers.append((W, b))
                i += 1
        rospy.loginfo("[nn_controller] Loaded %d-layer NN from %s", len(self.layers), path)

    def predict(self, x: np.ndarray) -> np.ndarray:
        out = np.asarray(x, dtype=np.float64).flatten()
        for k, (W, b) in enumerate(self.layers):
            out = out @ W + b
            if k < len(self.layers) - 1:   # ReLU on hidden layers only
                out = np.maximum(0.0, out)
        return out


# ── ROS node ──────────────────────────────────────────────────────────────────

class NNController:
    def __init__(self):
        rospy.init_node('nn_controller')

        self.nn          = NumpyNN(WEIGHTS_PATH)
        self.goal        = None   # (gx, gy) in map frame
        self.tf_listener = tf.TransformListener()

        self.cmd_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        rospy.Subscriber('/reference_pose', Pose2D, self._goal_cb)

        rospy.loginfo("[nn_controller] Ready — waiting for /reference_pose")
        rate = rospy.Rate(20)   # 20 Hz control loop
        while not rospy.is_shutdown():
            self._control_step()
            rate.sleep()

    # ── callbacks ─────────────────────────────────────────────────────────────

    def _goal_cb(self, msg: Pose2D):
        self.goal = (msg.x, msg.y)
        rospy.loginfo("[nn_controller] New goal → (%.3f, %.3f)", msg.x, msg.y)

    # ── helpers ───────────────────────────────────────────────────────────────

    def _get_map_pose(self):
        """Return (x, y, yaw) in the /map frame, or (None, None, None) on failure."""
        for base_frame in ('/base_footprint', '/base_link'):
            try:
                (trans, rot) = self.tf_listener.lookupTransform(
                    '/map', base_frame, rospy.Time(0))
                _, _, yaw = euler_from_quaternion(rot)
                return trans[0], trans[1], yaw
            except (tf.LookupException,
                    tf.ConnectivityException,
                    tf.ExtrapolationException):
                continue
        return None, None, None

    # ── control loop ──────────────────────────────────────────────────────────

    def _control_step(self):
        if self.goal is None:
            return

        x, y, theta = self._get_map_pose()
        if x is None:
            return

        gx, gy = self.goal
        dist   = np.hypot(gx - x, gy - y)
        cmd    = Twist()

        if dist > GOAL_THRESH:
            nn_in = np.array([x, y, theta, gx, gy])
            u     = self.nn.predict(nn_in)
            cmd.linear.x  = float(np.clip(u[0], -V_MAX, V_MAX))
            cmd.angular.z = float(np.clip(u[1], -W_MAX, W_MAX))

        self.cmd_pub.publish(cmd)


if __name__ == '__main__':
    try:
        NNController()
    except rospy.ROSInterruptException:
        pass
