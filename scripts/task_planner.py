#!/usr/bin/env python3
"""
Task Planner node — orchestrates frontier-based autonomous exploration.

Pipeline per cycle:
  1. Detect frontier cells on the current /map (free cells adjacent to unknown)
  2. Cluster them and score by information-gain minus travel cost
  3. Publish [sx, sy, gx, gy] on /start_goal → RRT node plans a path
  4. Receive /trajectory waypoints from the RRT node
  5. Forward each waypoint sequentially to /reference_pose → NN controller drives
  6. Repeat until no frontiers remain
"""

import rospy
import numpy as np
import tf
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Float64MultiArray
from geometry_msgs.msg import Pose2D
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point
from tf.transformations import euler_from_quaternion

# ── Tuning parameters ─────────────────────────────────────────────────────────
GOAL_THRESH       = 0.25   # m  — waypoint reached when robot is this close
WP_TIMEOUT        = 90.0   # s  — give up on a single waypoint after this
PLAN_TIMEOUT      = 12.0   # s  — wait for /trajectory after publishing /start_goal
FRONTIER_MIN_DIST = 0.5    # m  — ignore frontiers closer than this to robot
INFO_RADIUS       = 1.5    # m  — radius used for information-gain counting
CLUSTER_BW        = 1.0    # m  — greedy clustering bandwidth
EXPLORE_RATE_HZ   = 1      # Hz — outer planning loop rate
CTRL_RATE_HZ      = 10     # Hz — inner waypoint-following rate
STALL_CYCLES      = 5      # consecutive empty-frontier cycles → exploration done


# ── Frontier detection ─────────────────────────────────────────────────────────

def _detect_frontiers(grid_msg):
    """Return list of (x, y) world-frame frontier centroid arrays."""
    w   = grid_msg.info.width
    h   = grid_msg.info.height
    res = grid_msg.info.resolution
    ox  = grid_msg.info.origin.position.x
    oy  = grid_msg.info.origin.position.y

    data = np.array(grid_msg.data, dtype=np.int8).reshape((h, w))
    free    = (data == 0)
    unknown = (data == -1)

    # Frontier = free cell with at least one unknown 4-neighbour
    frontier = np.zeros((h, w), dtype=bool)
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        shifted_unknown = np.roll(unknown, shift=(dr, dc), axis=(0, 1))
        # Fix wrap-around edges
        if dr == -1:
            shifted_unknown[-1, :] = False
        elif dr == 1:
            shifted_unknown[0, :]  = False
        if dc == -1:
            shifted_unknown[:, -1] = False
        elif dc == 1:
            shifted_unknown[:, 0]  = False
        frontier |= (free & shifted_unknown)

    rows, cols = np.where(frontier)
    if len(rows) == 0:
        return []

    # Convert pixel → world-frame centres
    pts = np.column_stack([
        cols * res + ox + res * 0.5,
        rows * res + oy + res * 0.5,
    ])

    return _cluster_mean(pts, CLUSTER_BW)


def _cluster_mean(pts, bandwidth):
    """Greedy single-pass clustering → list of cluster-mean arrays."""
    used   = np.zeros(len(pts), dtype=bool)
    result = []
    for i in range(len(pts)):
        if used[i]:
            continue
        dists = np.linalg.norm(pts - pts[i], axis=1)
        mask  = dists < bandwidth
        result.append(pts[mask].mean(axis=0))
        used[mask] = True
    return result


def _information_gain(grid_msg, pt, r):
    """Count unknown cells within radius r metres of world point pt."""
    w   = grid_msg.info.width
    h   = grid_msg.info.height
    res = grid_msg.info.resolution
    ox  = grid_msg.info.origin.position.x
    oy  = grid_msg.info.origin.position.y
    data = np.array(grid_msg.data, dtype=np.int8).reshape((h, w))

    col_c  = (pt[0] - ox) / res
    row_c  = (pt[1] - oy) / res
    r_px   = int(r / res) + 1

    r0 = max(0, int(row_c) - r_px);  r1 = min(h, int(row_c) + r_px + 1)
    c0 = max(0, int(col_c) - r_px);  c1 = min(w, int(col_c) + r_px + 1)

    sub  = data[r0:r1, c0:c1]
    rows, cols = np.where(sub == -1)
    if len(rows) == 0:
        return 0.0

    xw = (cols + c0) * res + ox
    yw = (rows + r0) * res + oy
    return float(np.sum(np.hypot(xw - pt[0], yw - pt[1]) <= r)) * (res ** 2)


# ── ROS node ──────────────────────────────────────────────────────────────────

class TaskPlanner:
    def __init__(self):
        rospy.init_node('task_planner')

        self._map        = None
        self._trajectory = None      # list[(x, y)] from RRT node
        self._tf         = tf.TransformListener()

        # Subscriptions
        rospy.Subscriber('/map',        OccupancyGrid,     self._map_cb)
        rospy.Subscriber('/trajectory', Float64MultiArray, self._traj_cb)

        # Publishers
        self._sg_pub      = rospy.Publisher('/start_goal',     Float64MultiArray, queue_size=1)
        self._pose_pub    = rospy.Publisher('/reference_pose', Pose2D,            queue_size=1)
        self._marker_pub  = rospy.Publisher('/frontier_markers', Marker,          queue_size=1)

        rospy.loginfo("[task_planner] Waiting for /map …")
        while not rospy.is_shutdown() and self._map is None:
            rospy.sleep(0.2)

        rospy.loginfo("[task_planner] Map received — starting exploration loop")
        self._explore()

    # ── callbacks ─────────────────────────────────────────────────────────────

    def _map_cb(self, msg):
        self._map = msg

    def _traj_cb(self, msg):
        flat = list(msg.data)
        if len(flat) >= 2:
            self._trajectory = [(flat[i], flat[i + 1]) for i in range(0, len(flat) - 1, 2)]
        else:
            self._trajectory = []

    # ── helpers ───────────────────────────────────────────────────────────────

    def _robot_pose(self):
        """Return (x, y, yaw) in /map frame, or (None, None, None) on failure."""
        for base in ('/base_footprint', '/base_link'):
            try:
                (t, r) = self._tf.lookupTransform('/map', base, rospy.Time(0))
                _, _, yaw = euler_from_quaternion(r)
                return t[0], t[1], yaw
            except Exception:
                continue
        return None, None, None

    def _best_frontier(self, frontiers, rx, ry):
        """Score frontiers by information gain minus distance; return best."""
        best, best_score = None, -np.inf
        for pt in frontiers:
            dist = np.hypot(pt[0] - rx, pt[1] - ry)
            if dist < FRONTIER_MIN_DIST:
                continue
            ig    = _information_gain(self._map, pt, INFO_RADIUS)
            score = ig - dist
            if score > best_score:
                best_score = score
                best = pt
        return best

    def _publish_frontier_markers(self, frontiers):
        """Visualize frontier centroids in RViz."""
        m = Marker()
        m.header.frame_id = 'map'
        m.header.stamp    = rospy.Time.now()
        m.ns              = 'frontiers'
        m.id              = 0
        m.type            = Marker.SPHERE_LIST
        m.action          = Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.2
        m.color.r = 1.0; m.color.g = 0.5; m.color.b = 0.0; m.color.a = 1.0
        for pt in frontiers:
            p = Point(); p.x = pt[0]; p.y = pt[1]; p.z = 0.0
            m.points.append(p)
        self._marker_pub.publish(m)

    def _request_path(self, sx, sy, gx, gy):
        """Clear cached trajectory and send a new planning request."""
        self._trajectory = None
        msg = Float64MultiArray()
        msg.data = [sx, sy, gx, gy]
        self._sg_pub.publish(msg)

    def _follow_trajectory(self, path):
        """Drive the robot along the RRT path by feeding waypoints to NN controller."""
        rate = rospy.Rate(CTRL_RATE_HZ)
        for i, (gx, gy) in enumerate(path):
            rospy.loginfo("[task_planner] WP %d/%d → (%.2f, %.2f)", i + 1, len(path), gx, gy)
            pose_msg = Pose2D(); pose_msg.x = gx; pose_msg.y = gy
            self._pose_pub.publish(pose_msg)

            deadline = rospy.Time.now() + rospy.Duration(WP_TIMEOUT)
            while not rospy.is_shutdown():
                if rospy.Time.now() > deadline:
                    rospy.logwarn("[task_planner] Timeout on WP %d — skipping", i + 1)
                    break
                rx, ry, _ = self._robot_pose()
                if rx is not None and np.hypot(gx - rx, gy - ry) < GOAL_THRESH:
                    rospy.loginfo("[task_planner] ✓ WP %d reached", i + 1)
                    break
                rate.sleep()

    # ── main exploration loop ──────────────────────────────────────────────────

    def _explore(self):
        rate          = rospy.Rate(EXPLORE_RATE_HZ)
        stall_counter = 0

        while not rospy.is_shutdown():
            frontiers = _detect_frontiers(self._map)
            rospy.loginfo("[task_planner] %d frontier clusters detected", len(frontiers))

            if not frontiers:
                stall_counter += 1
                if stall_counter >= STALL_CYCLES:
                    rospy.loginfo("[task_planner] Exploration complete — map fully covered.")
                    break
                rate.sleep()
                continue
            stall_counter = 0

            self._publish_frontier_markers(frontiers)

            rx, ry, _ = self._robot_pose()
            if rx is None:
                rospy.logwarn("[task_planner] Could not get robot pose — retrying")
                rate.sleep()
                continue

            goal = self._best_frontier(frontiers, rx, ry)
            if goal is None:
                rospy.logwarn("[task_planner] All frontiers too close — waiting")
                rate.sleep()
                continue

            rospy.loginfo("[task_planner] Selected frontier (%.2f, %.2f)", goal[0], goal[1])
            self._request_path(rx, ry, goal[0], goal[1])

            # Wait for RRT to respond on /trajectory
            deadline = rospy.Time.now() + rospy.Duration(PLAN_TIMEOUT)
            while not rospy.is_shutdown() and self._trajectory is None:
                if rospy.Time.now() > deadline:
                    rospy.logwarn("[task_planner] RRT timeout — replanning")
                    break
                rospy.sleep(0.1)

            if self._trajectory:
                self._follow_trajectory(self._trajectory)

            rate.sleep()

        rospy.loginfo("[task_planner] Exploration loop exited.")


if __name__ == '__main__':
    try:
        TaskPlanner()
    except rospy.ROSInterruptException:
        pass
