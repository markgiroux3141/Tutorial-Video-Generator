"""The channel's character: a musical note that learns along with the viewer.

rig.py     the pose's numbers -> vector shapes
poses.py   named poses, expressions and mouth shapes
draw.py    shapes -> pixels (Cairo)
"""

from .rig import Pose, Shape, build

__all__ = ["Pose", "Shape", "build"]
