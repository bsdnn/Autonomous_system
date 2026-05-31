"""
RRT path planner (pure Python, no ROS).

The occupancy grid is passed as a 2-D numpy array (height × width) in the
same orientation as ROS OccupancyGrid:
  - row 0 → y = origin_y  (bottom of the map)
  - col 0 → x = origin_x  (left  of the map)
  - value 0   → free
  - value 100 → occupied  (treated as obstacle)
  - value 127 → unknown   (treated as obstacle for collision checks)
"""

import math
import random
import numpy as np


class _Node:
    __slots__ = ('x', 'y', 'parent')

    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.parent = None

    def dist(self, other):
        return math.hypot(self.x - other.x, self.y - other.y)


def _world_to_rc(x_w, y_w, ox, oy, res):
    """World (x, y) → (row, col) integer pixel indices."""
    col = (x_w - ox) / res
    row = (y_w - oy) / res
    return int(round(row)), int(round(col))


def _collision_free(n1, n2, grid, ox, oy, res, step_m=0.05):
    """
    Check whether the straight segment n1→n2 is collision-free.
    Samples the segment at intervals of *step_m* metres and rejects any
    sample that falls on an occupied (100) or unknown (127) cell.
    """
    dist = n1.dist(n2)
    steps = max(int(dist / step_m) + 1, 2)
    h, w = grid.shape

    for i in range(steps + 1):
        t = i / steps
        xw = n1.x + t * (n2.x - n1.x)
        yw = n1.y + t * (n2.y - n1.y)
        r, c = _world_to_rc(xw, yw, ox, oy, res)
        if not (0 <= r < h and 0 <= c < w):
            return False
        v = grid[r, c]
        if v != 0:          # occupied or unknown
            return False
    return True


def rrt_plan(start_w, goal_w, grid, resolution, origin,
             max_iter=8000, step_m=0.3, goal_bias=0.12):
    """
    Plan a path from *start_w* to *goal_w* using RRT.

    Parameters
    ----------
    start_w, goal_w : (x, y) in world/map metres
    grid            : numpy array (height × width), values 0/100/127
    resolution      : metres per cell
    origin          : (ox, oy) — world coords of cell (0, 0)
    max_iter        : maximum RRT iterations
    step_m          : tree growth step in metres
    goal_bias       : probability of sampling the goal directly

    Returns
    -------
    path_world : list of (x, y) tuples in map frame, start → goal
                 or [start_w, goal_w] if planning fails
    """
    h, w = grid.shape
    ox, oy = origin

    x_min = ox
    x_max = ox + w * resolution
    y_min = oy
    y_max = oy + h * resolution

    start_node = _Node(*start_w)
    goal_node  = _Node(*goal_w)
    tree = [start_node]
    goal_thr = step_m * 1.5

    for it in range(max_iter):
        # Sample
        if random.random() < goal_bias:
            rx, ry = goal_w
        else:
            rx = random.uniform(x_min, x_max)
            ry = random.uniform(y_min, y_max)
        rand = _Node(rx, ry)

        # Nearest
        nearest = min(tree, key=lambda n: n.dist(rand))

        # Steer
        d = nearest.dist(rand)
        if d > step_m:
            ratio = step_m / d
            nx = nearest.x + ratio * (rand.x - nearest.x)
            ny = nearest.y + ratio * (rand.y - nearest.y)
        else:
            nx, ny = rand.x, rand.y

        new = _Node(nx, ny)

        # Check new node is in bounds and free
        r, c = _world_to_rc(nx, ny, ox, oy, resolution)
        if not (0 <= r < h and 0 <= c < w):
            continue
        if grid[r, c] != 0:
            continue
        if not _collision_free(nearest, new, grid, ox, oy, resolution):
            continue

        new.parent = nearest
        tree.append(new)

        if it % 1000 == 0:
            rospy_log(f"RRT iter {it}, tree size {len(tree)}")

        # Goal check
        if new.dist(goal_node) < goal_thr:
            if _collision_free(new, goal_node, grid, ox, oy, resolution):
                goal_node.parent = new
                path = []
                cur = goal_node
                while cur is not None:
                    path.append((cur.x, cur.y))
                    cur = cur.parent
                path.reverse()
                rospy_log(f"RRT: path found in {it} iters ({len(path)} waypoints)")
                return path

    rospy_log("RRT: no path found, returning straight line")
    return [start_w, goal_w]


# Lazy import so this module works without ROS installed (unit tests)
def rospy_log(msg):
    try:
        import rospy
        rospy.loginfo(msg)
    except Exception:
        print(msg)
