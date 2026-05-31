#!/usr/bin/env python3
"""
RRT planning node.

Subscribes  : /map          (nav_msgs/OccupancyGrid)
              /start_goal   (std_msgs/Float64MultiArray)  [sx, sy, gx, gy]
Publishes   : /trajectory   (std_msgs/Float64MultiArray)  [x0,y0, x1,y1, ...]
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rospy
import numpy as np
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Float64MultiArray

from rrt import rrt_plan


class RRTPlannerNode:
    def __init__(self):
        rospy.init_node('rrt_node')

        self._grid     = None
        self._res      = None
        self._origin   = None

        rospy.Subscriber('/map',        OccupancyGrid,    self._map_cb,  queue_size=1)
        rospy.Subscriber('/start_goal', Float64MultiArray, self._sg_cb,  queue_size=1)
        self._traj_pub = rospy.Publisher('/trajectory', Float64MultiArray, queue_size=1, latch=True)

        rospy.loginfo("[rrt_node] Ready — waiting for /map and /start_goal")
        rospy.spin()

    # ── callbacks ────────────────────────────────────────────────────────────

    def _map_cb(self, msg):
        w   = msg.info.width
        h   = msg.info.height
        res = msg.info.resolution
        ox  = msg.info.origin.position.x
        oy  = msg.info.origin.position.y

        raw  = np.array(msg.data, dtype=np.int8).reshape((h, w))
        # Convert to 0 = free, 100 = occupied, 127 = unknown
        grid = np.full((h, w), 127, dtype=np.int8)
        grid[raw == 0]   = 0
        grid[raw == 100] = 100
        # -1 (unknown) stays as 127

        self._grid   = grid
        self._res    = res
        self._origin = (ox, oy)
        rospy.loginfo_once("[rrt_node] Map received: %dx%d @ %.3f m/cell", w, h, res)

    def _sg_cb(self, msg):
        if self._grid is None:
            rospy.logwarn("[rrt_node] No map yet — ignoring start_goal")
            return

        sx, sy, gx, gy = msg.data[:4]
        rospy.loginfo("[rrt_node] Planning: start=(%.2f,%.2f) goal=(%.2f,%.2f)", sx, sy, gx, gy)

        path = rrt_plan(
            start_w   = (sx, sy),
            goal_w    = (gx, gy),
            grid      = self._grid,
            resolution= self._res,
            origin    = self._origin,
        )

        flat = Float64MultiArray()
        flat.data = [coord for wp in path for coord in wp]
        self._traj_pub.publish(flat)
        rospy.loginfo("[rrt_node] Published trajectory with %d waypoints", len(path))


if __name__ == '__main__':
    try:
        RRTPlannerNode()
    except rospy.ROSInterruptException:
        pass
