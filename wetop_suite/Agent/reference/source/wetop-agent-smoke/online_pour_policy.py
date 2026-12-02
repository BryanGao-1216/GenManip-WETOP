"""BuyCode high, RGB SAM 3 and the Lift2 wrist interface for a remote pour episode."""
import base64
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from eval_core import ARMS, TokenHub, targets_from_decision, to_rotation
from sam3_rgb import COLORS, RGBSam, annotate
from tokenhub_response import complete

VIEWS = ('overlook', 'top', 'left', 'right')
# The two Lift2 shoulder bases have identical rotations. The USD asset gives a
# 0.49684 m baseline. Using their midpoint avoids depending on lift height/world pose.
BASE = {'left': np.array([0., .24842, 0.]), 'right': np.array([0., -.24842, 0.])}
SLIDER = .044
TICKS = 15

INSTRUCTION = '''Control one real-time-stepped WET-OP Lift2 simulation episode. Complete the ONLINE task text. Choose the next bimanual action yourself. You get four synchronized RGB views plus numeric robot feedback. The two reference notes below contain experience, not a prescribed trajectory. The online observation uses a shared ROBOT coordinate frame: origin at midpoint of the two arm mounts; +x forward over bench, +y robot's left, +z up. Left and right wrist positions, fingertip estimates, translation d and rotation vector r are ALL in these shared axes, in metres and radians. This frame specification supersedes the local world frame described in the notes. The left and right wrist cameras move with their arms. Check motion signs against multiple images. Quaternion = wxyz. Nominal fingertip midpoint is wrist + rotation applied to [.158,0,0]; it is NOT an object measurement. The two slider readings are metres. g=1 opens, g=0 closes, null preserves commanded opening, and an unchanged wrist uses zero d and r. Controller clips each arm's translation norm at .01125 m and rotation norm at .075 rad per 15 ticks; small steps near objects, use available range in free space. Each scene is frozen during inference.
Each input shows raw 640x480 RGB on the left and a crop enlarged on the right. SAM 3 orange = graduated cylinder, cyan = flask. Missing or inaccurate silhouettes can occur, especially with transparent vessels and occlusion. A box covers a visible contour, not the mouth or a 3D point. You can give an optional new SAM positive pixel for a missing/mistaken mask when the object itself is clearly visible, using raw left-panel integer pixel (x,y). Use recent measured movement, finger readbacks and visible object following to verify progress. Follow the handedness specified by the task. Maintain a short operational memory of verified holds, problems, and next subgoal. Use the native time budget productively; continue recovery while feasible. Set stop=true only after visibly completing the task and returning the vessels, or when no safe further action is possible. A stop keeps the measured pose for the remaining native episode. Reply only with JSON {"reason":"previous observed result and next motion/check", "memory":"short current operational memory", "stop":false, "left":{"d":[0,0,0],"r":[0,0,0],"g":null},"right":{"d":[0,0,0],"r":[0,0,0],"g":null}}. Optional sam_points is {"view":{"flask":[x,y],"cylinder":[x,y]}}. Only the following two text sections provide prior experience. Measurements, images and task on the current turn take precedence.
'''


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def append(path, value):
    with path.open('a', encoding='utf-8') as log:
        log.write(compact(value) + '\n')


def frame(obs, name):
    rgb = np.asarray(obs[f'video.{name}_camera_view'])
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f'Invalid RGB shape in {name}: {rgb.shape}')
    return rgb


def small_views(obs):
    return {v: cv2.resize(frame(obs,v), (640,480), interpolation=cv2.INTER_AREA) for v in VIEWS}


def save_jpeg(path, rgb, quality=91):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality]):
        raise OSError(f'Cannot write {path}')


def measured(obs):
    sliders = np.asarray(obs['state.gripper'], dtype=float).reshape(2, 2)
    pairs = obs['state.ee_pose']
    if len(pairs) == 14:
        pairs = np.asarray(pairs, dtype=float).reshape(2,7).tolist()
    if len(pairs) != 2:
        raise ValueError('Expected two measured flange poses')
    result = {}
    for i,(arm,pair) in enumerate(zip(ARMS, pairs, strict=True)):
        p,q = (pair[:3], pair[3:]) if len(pair) == 7 else pair
        pos = np.asarray(p, dtype=float).reshape(3) + BASE[arm]
        q = np.asarray(q, dtype=float).reshape(4)
        if not np.all(np.isfinite(np.r_[pos, q, sliders[i]])) or abs(np.linalg.norm(q)-1) > .002:
            raise ValueError('Invalid wrist or finger feedback')
        tip = pos + to_rotation(q).apply([.158,0.,0.])
        result[arm] = dict(position=pos.round(7).tolist(), quaternion_wxyz=q.round(8).tolist(),
                           tip_midpoint_nominal=tip.round(6).tolist(), sliders_m=sliders[i].round(7).tolist(),
                           gripper_opening=round(float(np.clip(np.mean(sliders[i])/SLIDER,0.,1.)),5))
    return result


class OnlineMasks(RGBSam):
    def __init__(self, folder):
        super().__init__(folder, initial_points={})

    def observe_rgb(self, step, frames, directory):
        self.step = step
        gray = {v: cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for v,f in frames.items()}
        masks = {o:{} for o in COLORS}
        report = {v:{} for v in VIEWS}
        jobs = [(v,o,frames[v],gray[v],step,True) for v in VIEWS for o in COLORS]
        for (v,o),mask,rec,state in self.jobs.map(self._track_one, jobs):
            report[v][o] = rec
            if state is not None:
                self.prev[v,o] = state
            else:
                self.prev.pop((v,o),None)
            if mask is not None:
                masks[o][v] = mask
        for v in VIEWS:
            if v in masks['flask'] and v in masks['cylinder']:
                a,b = masks['flask'][v],masks['cylinder'][v]
                if np.count_nonzero(a & b) > .5*min(a.sum(),b.sum()):
                    for o in COLORS:
                        masks[o].pop(v); self.prev.pop((v,o),None)
                        report[v][o] = {'status':'ambiguous_instance_overlap'}
            for o in COLORS:
                if v in masks[o] and not cv2.imwrite(str(directory/f'{v}-{o}.png'),masks[o][v]*255):
                    raise OSError('Failed to write mask')
            save_jpeg(directory/f'{v}.jpg', annotate(frames[v],v,masks,None,{}))
        self.previous_gray = gray
        return report

    def apply_points(self, frames, points):
        accepted = {}
        if not isinstance(points,dict):
            return accepted
        for v,items in points.items():
            if v not in VIEWS or not isinstance(items,dict):
                continue
            for o,xy in items.items():
                if o not in COLORS or not isinstance(xy,(tuple,list)) or len(xy)!=2:
                    continue
                h, w = frames[v].shape[:2]
                if not all(type(k) is int for k in xy) or not (0<=xy[0]<w and 0<=xy[1]<h):
                    continue
                _,mask,rec,state = self._track_one((v,o,frames[v],self.previous_gray[v],self.step,True),click=xy)
                if mask is not None:
                    self.prev[v,o] = state
                else:
                    self.prev.pop((v,o),None)
                accepted.setdefault(v,{})[o] = dict(pixel=xy, result=rec)
        return accepted


class Policy:
    max_translation_m = .01125
    max_rotation_rad = .075

    def __init__(self, folder, key, sam, instructions):
        self.folder = folder
        self.planner = TokenHub(key, folder/'decisions.jsonl')
        self.sam = sam
        self.instructions = instructions
        self.history = deque(maxlen=6)
        self.gripper_goals = None
        self.state = {}
        self.memory = ''

    def eef(self):
        return self.state

    def choose(self, obs):
        step = int(obs['timestep'])
        self.state = measured(obs)
        if self.gripper_goals is None:
            self.gripper_goals = [self.state[a]['gripper_opening'] for a in ARMS]
        directory = self.folder/'model-inputs'/f'{step:06}'
        directory.mkdir(parents=True)
        frames = small_views(obs)
        masks = self.sam.observe_rgb(step, frames, directory)
        packet = dict(task=obs['instruction'],tick=step,image_order=VIEWS,wrists=self.state,
                      gripper_goals=self.gripper_goals,recent=list(self.history),memory=self.memory,
                      sam_rgb_masks=masks)
        (directory/'state.json').write_text(compact(packet))
        images = [{'type':'input_image','image_url':'data:image/jpeg;base64,' +
                   base64.b64encode((directory/f'{v}.jpg').read_bytes()).decode('ascii')} for v in VIEWS]
        feedback = ''
        replace_key = 0
        for attempt in range(1,6):
            payload = [{'type':'input_text','text':compact(dict(packet,format_feedback=feedback))}, *images]
            try:
                action,usage = complete(self.planner,self.instructions,payload,4800,'high',host='api.buycode.tech',
                                        model='gpt-6-astra',proxy=('127.0.0.1',7897), timeout_s=200)
                targets = targets_from_decision(self,action)
                break
            except Exception as exc:
                msg = str(exc).replace(self.planner.key,'[redacted]')[:240]
                append(self.folder/'api-events.jsonl',dict(tick=step,attempt=attempt,error=msg))
                if any(s in msg for s in ('HTTP 401','HTTP 402','HTTP 403')):
                    if replace_key or attempt==5:
                        raise RuntimeError(msg) from None
                    from buycode_smoke import prompt_key
                    replace_key += 1
                    print(f'BuyCode returned {msg}; waiting for replacement in local dialog',flush=True)
                    self.planner.key = prompt_key('BuyCode Key 被拒绝 · 如需继续本回合请重新粘贴')
                elif attempt==5:
                    raise
                elif isinstance(exc,(ValueError,KeyError,TypeError)):
                    feedback = 'Correct the JSON schema and return finite 3-vectors and valid g, reason, stop.'
                else:
                    time.sleep(min(15,attempt*3))
        self.gripper_goals = [targets[a]['gripper'] for a in ARMS]
        self.memory = str(action.get('memory',self.memory))[:750]
        reseeded = self.sam.apply_points(frames, action.get('sam_points'))
        append(self.folder/'decisions.jsonl', dict(tick=step,call=self.planner.calls,reasoning='high',
               model='gpt-6-astra',action=action,targets_robot=targets,measured_start=self.state,usage=usage,
               sam_points_applied=reseeded,input_directory=str(directory.relative_to(self.folder))))
        return action,targets


def action_sequence(start, targets):
    """Interpolate the measured wrists to absolute native IK targets, then let servos settle."""
    paths = {}
    for a in ARMS:
        p,q = np.array(start[a]['position']), to_rotation(start[a]['quaternion_wxyz'])
        delta = np.asarray(targets[a]['position']) - p
        rotation = (to_rotation(targets[a]['quaternion_wxyz'])*q.inv()).as_rotvec()
        paths[a]=(p,q,delta,rotation)
    result=[]
    for i in range(TICKS):
        s=min((i+1)/8,1.)
        s=s*s*(3-2*s)
        poses=[]
        for a in ARMS:
            p,q,d,r=paths[a]
            xyz=(p+d*s-BASE[a]).tolist()
            wxyz=(Rotation.from_rotvec(r*s)*q).as_quat(scalar_first=True).tolist()
            finger=SLIDER*targets[a]['gripper']
            poses.append([xyz,wxyz,[finger,finger]])
        result.append(dict(control_type='ee_pose',is_rel=False,action=poses,base_is_rel=True,base_motion=[0.,0.,0.]))
    return result
