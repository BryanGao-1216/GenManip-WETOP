"""Per-arm motion checks using only observations available to the policy."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from wetop_cameras import CAMERAS

ARMS = ("left", "right")
VIEWS = tuple(CAMERAS.values())
GUIDANCE = """
For each arm also return scene (one of clear, near, displaced, uncertain) and follow_views
(an array of camera names). Use near when either finger is near a vessel. Use displaced
if during an open approach the vessel shifts or tilts; stop pushing and retreat straight
up open, then realign. Free motion is capped at 25 mm, near or uncertain at 8 mm.
Use binary gripper goals (1 open, 0 close). Close at a stationary wrist. If almost fully
open after close, hold briefly or reopen and realign. For a grasp, first request a small
vertical test lift. To verify it compare the trial reference frames with the current views:
include a camera name in follow_views only if the vessel itself rose with the fingers
relative to the table in that view. Two agreeing views are required for further carrying
or tilting. Leave follow_views empty if uncertain or if a previously held vessel slips.
Reopen to abandon a failed trial. Gate state and applied action are reported each turn.
"""


class ActionGate:
    def __init__(self, path):
        self.path = path
        self.trials = {}
        self.last = {}

    def apply(self, case, decision, targets):
        if decision['stop']:
            return targets
        for arm in ARMS:
            part = decision[arm]
            if part.get('scene') not in ('clear', 'near', 'uncertain', 'displaced'):
                raise ValueError("Each arm needs a valid scene")
            views = part.get('follow_views')
            if not isinstance(views, list) or any(v not in VIEWS for v in views):
                raise ValueError("Invalid follow_views")
            if part['g'] not in (0, 1, None):
                raise ValueError("Use binary opening or null")
        current = case.eef()
        for arm in ARMS:
            intent = decision[arm]
            scene = intent['scene']
            pose = current[arm]
            target = targets[arm]
            p = np.array(pose['position'])
            q = Rotation.from_quat(pose['quaternion_wxyz'], scalar_first=True)
            d = np.array(target['position']) - p
            r = (Rotation.from_quat(target['quaternion_wxyz'], scalar_first=True) * q.inv()).as_rotvec()
            opened = pose['gripper_opening']
            trial = self.trials.get(arm)
            status = 'free'
            if target['gripper'] >= .5:
                self.trials.pop(arm, None)
                if scene == 'displaced':
                    status = 'stop_push_retreat_up'
                    d = np.array([0., 0., np.clip(d[2], 0, .008)])
                    r[:] = 0
                else:
                    limit = .025 if scene == 'clear' else .008
                    status = 'clear_approach' if scene == 'clear' else 'near_approach'
                    d *= min(1., limit / max(np.linalg.norm(d), 1e-9))
                    r *= min(1., (.12 if scene == 'clear' else .04) / max(np.linalg.norm(r), 1e-9))
            elif case.gripper_goals[ARMS.index(arm)] >= .5 or opened >= .90:
                status = 'close_at_fixed_wrist'
                self.trials.pop(arm, None)
                d[:] = r[:] = 0
            else:
                if trial is None and d[2] > 0:
                    trial = {'base_z': p[2], 'step': case.sim_steps,
                             'images': {v: case.obs[f'video.{v}_view']['data'] for v in VIEWS}}
                    self.trials[arm] = trial
                if trial is not None and (trial.get('verified') or p[2] >= trial['base_z'] + .004):
                    trial['verified'] = len(set(intent['follow_views'])) >= 2
                if trial and trial.get('verified'):
                    status = 'verified_carry'
                else:
                    status = 'verify_with_vertical_probe' if trial else 'await_vertical_probe'
                    ceiling = max(0., trial['base_z'] + .008 - p[2]) if trial else 0.
                    d = np.array([0., 0., np.clip(d[2], 0, ceiling)])
                    r[:] = 0
            target['position'] = (p + d).tolist()
            target['quaternion_wxyz'] = (Rotation.from_rotvec(r) * q).as_quat(scalar_first=True).tolist()
            self.last[arm] = dict(status=status, actual_opening=opened, goal=target['gripper'],
                                  applied_delta=d.tolist(), applied_rotation=r.tolist(),
                                  trial_step=self.trials.get(arm, {}).get('step'))
        with self.path.open('a') as f:
            f.write(json.dumps({'step': case.sim_steps, 'requested': decision, 'applied': self.last}) + '\n')
        return targets
