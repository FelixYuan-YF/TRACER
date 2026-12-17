"""Convert ordered WBench navigation commands to native Matrix control arrays."""
from __future__ import annotations
import numpy as np
from data_utils.hyworld_i2v_data import normalize_camera_action

def normalize_navigation(actions):
    if not isinstance(actions, (list, tuple)) or not actions:
        raise ValueError('Matrix pose_actions must be a nonempty list of navigation commands')
    return tuple((normalize_camera_action(action) for action in actions))

def navigation_controls(actions, num_frames, mouse_magnitude=0.1):
    """Equal turn durations, aligned to Matrix's first-frame + four-frame groups.

    Matrix channels: keyboard [W,S,A,D,unused,unused], mouse [pitch,yaw].
    Native camera_up is +pitch; camera_l is -yaw. Magnitude 0.1 matches
    Matrix's conditions.py (1.5 degrees/frame in its camera integrator).
    This preserves command directions/order, not absolute world-unit poses.
    """
    actions = normalize_navigation(actions)
    if num_frames < 5 or (num_frames - 1) % 4:
        raise ValueError('Matrix controls need num_frames = 4*n + 1')
    if not np.isfinite(mouse_magnitude) or not 0.02 <= mouse_magnitude <= 1:
        raise ValueError('Matrix mouse magnitude must be in [0.02,1] (native deadzone is 0.02)')
    groups = (num_frames - 1) // 4
    if len(actions) > groups:
        raise ValueError(f'Cannot fit {len(actions)} navigation turns into {groups} four-frame groups; increase num_iterations')
    keyboard = np.zeros((num_frames, 6), dtype=np.float32)
    mouse = np.zeros((num_frames, 2), dtype=np.float32)
    (base, remainder) = divmod(groups, len(actions))
    cursor = 1
    for (i, action) in enumerate(actions):
        end = cursor + 4 * (base + (i < remainder))
        for part in action.split('+'):
            if part in ('w', 's', 'a', 'd'):
                keyboard[cursor:end, ('w', 's', 'a', 'd').index(part)] = 1
            elif part in ('up', 'down'):
                mouse[cursor:end, 0] = mouse_magnitude if part == 'up' else -mouse_magnitude
            elif part in ('left', 'right'):
                mouse[cursor:end, 1] = -mouse_magnitude if part == 'left' else mouse_magnitude
        cursor = end
    keyboard[0] = keyboard[1]
    mouse[0] = mouse[1]
    return (keyboard, mouse)
