"""--robot.type=so101_remote_shear: the real SO-101 follower on the Pi, with the basil cut point in the birdseye frames.

Imported automatically by every lerobot command because the package name starts with lerobot_robot_.
"""
from .config_so101_remote_shear import SO101RemoteShearConfig
from .so101_remote_shear import SO101RemoteShear

__all__ = ["SO101RemoteShear", "SO101RemoteShearConfig"]
