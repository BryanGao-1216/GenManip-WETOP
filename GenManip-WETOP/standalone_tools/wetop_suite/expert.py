"""Cartesian feedback controller for the Lift2 joint drives on the physical stage."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from robot import TCP

ARMS = ("left", "right")
FINGER = 0.044
# Offsets to seat the inner finger pads on the part, in the object's local frame.
SEATING = {
    "bar": (0, 0, -0.003),
    "beaker": (0, 0, -0.009),
    "dish": (0, 0, -0.007),
    "funnel": (0, 0, -0.009),
    "boat": (0, 0, -0.005),
    "stopper": (0, 0, -0.008),
    "centrifuge_tube": (0, 0, -0.010),
    "test_tube": (0, 0, -0.008),
}


class Expert:
    """Use measured link transforms and articulation Jacobians to drive both wrists."""

    period = 6

    def __init__(self, robot, indices, states, metadata, actions, folder, joints):
        self.robot = robot
        self.view = robot._articulation_view
        self.states = states
        self.kinds = metadata["assets"]
        self.indices = indices
        self.mobile = [robot.dof_names.index(f"mobile_translate_{a}") for a in "xy"]
        self.dofs = np.array(self.mobile + indices["left"][:6] + indices["right"][:6])
        self.command = robot.get_joint_positions().copy()
        self.limits = self.view.get_dof_limits()[0, self.dofs].copy().T
        self.limits[:, :2] = [[-0.30, -0.65], [0.20, 0.65]]
        self.home = np.array([states[0]["arms"][a][0] for a in ARMS])
        self.wrists = {}
        self.links = {}
        jac = self.view.get_jacobians()[0]
        for arm in ARMS:
            def belongs(i):
                return abs(jac[i-1, 3:, indices[arm][0]]).max() > 0.1
            self.links[arm] = np.array([
                next(i for i, name in enumerate(self.view.body_names) if name == f"link{n}" and belongs(i))
                for n in range(1, 7)
            ])
            self.wrists[arm] = self.links[arm][-1]
        self.goal_p = np.array([[s["arms"][a][0] for a in ARMS] for s in states])
        self.goal_q = np.array([[s["arms"][a][1] for a in ARMS] for s in states])
        self.goal_jaw = np.array([[s["arms"][a][2] * FINGER for a in ARMS] for s in states])
        self.nominal_jaw = self.goal_jaw.copy()
        self.seating={}
        self._prepare_grips(metadata, actions)
        self._precision_grasps(metadata)
        # Keep an unsupported tube upright in the water throughout incubation.
        for ei,action in enumerate(actions):
            if action[0]=="reaction":
                before, after=metadata["events"][ei-1],metadata["events"][ei+1]
                tube=action[1]
                held=[i for i in range(before["first_frame"],after["last_frame"]+1)
                      if self.states[i]["grasped_by"].get(tube)=="left"]
                end=max(i for i in held if i<=before["last_frame"])
                start=min(i for i in held if i>=after["first_frame"])
                # The reference records the exact seated point on the first release frame.
                self.goal_p[end+1:start,0]=self.goal_p[end,0]
                self.goal_q[end+1:start,0]=self.goal_q[end,0]
                self.goal_jaw[end+1:start,0]=self.goal_jaw[end,0]
        if "funnel" in self.kinds:
            moves=[e for e in metadata["events"] if e["phase"]=="move/funnel"]
            if len(moves)==2:
                held=[i for i,s in enumerate(states) if s["grasped_by"].get("funnel")=="right"]
                end=max(i for i in held if i<=moves[0]["last_frame"])
                start=min(i for i in held if i>=moves[1]["first_frame"])
                self.goal_p[end+1:start,1]=self.goal_p[end,1]
                self.goal_q[end+1:start,1]=self.goal_q[end,1]
                self.goal_jaw[end+1:start,1]=self.goal_jaw[end,1]
        self.details = {}
        from expert_ik import joint_plan
        from omni.isaac.core.prims import XFormPrim
        from robot import ROOT
        bases = []
        ref = []
        for arm,code in zip(ARMS,("fl","fr")):
            p,q = XFormPrim(f"{ROOT}/{code}/base_link").get_world_pose()
            bases.append((np.asarray(p,dtype=float),Rotation.from_quat(np.roll(q,-1)).as_matrix()))
            keys=np.array([e[0] for e in joints[arm]])
            vals=np.array([e[1] for e in joints[arm]])
            ref.append(np.array([np.interp(np.arange(len(states)),keys,v) for v in vals.T]).T)
        engaged=np.zeros((len(states),2))
        for a,arm in enumerate(ARMS):
            mask=np.array([arm in state["grasped_by"].values() for state in states])
            for offset in range(-7,8):
                i=np.nonzero(mask)[0]+offset
                i=i[(i>=0)&(i<len(mask))]
                engaged[i,a]=np.maximum(engaged[i,a],1.-abs(offset)/8.)
        for ev,action in zip(metadata["events"],actions):
            arm=next((v for v in action[2:] if isinstance(v,str) and v in ARMS),None)
            if arm is None or action[:3]==["actuate","centrifuge","Lid"]:
                continue
            a=ARMS.index(arm)
            first,last=ev["first_frame"],ev["last_frame"]
            for i in range(first,last+1):
                ramp=min(1.,(i-first+1)/6.,(last-i+1)/6.)
                engaged[i,a]=max(engaged[i,a],ramp)
        base_path=None
        if "stopper" in self.kinds:
            # Stage the base before the bimanual grasp; keep the bottle hand steady
            # while the opposite shoulder reaches over it.
            base_path=np.clip(np.arange(len(states))/10.,0,1)[:,None]*np.array([-.13,.012])
        self.fixed_base=base_path is not None
        self.plan = joint_plan(folder.parent.parent/"assets/lift2/R5a.urdf",bases,self.goal_p,self.goal_q,self.home,np.column_stack(ref),engaged,base_path)
        self.dofs[:2] = self.mobile[::-1]  # X on the tabletop is the second base slide.
        self.bounds = self.view.get_dof_limits()[0,self.dofs].T
        self.feedback = np.zeros(14)
        self.focus = [[None,None] for s in states]
        for a,arm in enumerate(ARMS):
            for ev,action in zip(metadata["events"],actions):
                first,last=ev["first_frame"],ev["last_frame"]
                name=action[1]
                held=[i for i in range(first,last+1) if states[i]["grasped_by"].get(name)==arm]
                if held:
                    for i in range(first,held[0]):
                        self.focus[i][a]=(name,False)
            for i,s in enumerate(states):
                for name,hand in s["grasped_by"].items():
                    if hand==arm:
                        self.focus[i][a]=(name,True)
        self.plan_velocity=np.gradient(self.plan,axis=0)

    def _prepare_grips(self, metadata, actions):
        for ev, action in zip(metadata["events"], actions):
            first, last = ev["first_frame"], ev["last_frame"] + 1
            op, name = action[:2]
            if op in ("press", "tare"):
                key = name + "/" + (action[2] if op == "press" else "Tare")
                for i in range(first, last):
                    depth = self.states[i]["joints"].get(key, 0) / (0.003 if op == "press" else 0.0012)
                    self.goal_p[i, 1] += [0, depth * 0.005, -depth * 0.003 if op == "tare" else 0]
            if op=="actuate" and action[2]=="Lid":
                self.goal_p[first:last,1]=self.goal_p[0,1]
                self.goal_q[first:last,1]=self.goal_q[0,1]
                self.goal_jaw[first:last,1]=FINGER
            if op == "actuate" and action[2] in ("Valve", "Knob","Door"):
                self._turn(ev, action)
            for a, arm in enumerate(ARMS):
                targets = {obj for i in range(first, last) for obj, hand in self.states[i]["grasped_by"].items() if hand == arm}
                for obj in targets:
                    kind = self.kinds[obj]
                    held = [i for i in range(first, last) if self.states[i]["grasped_by"].get(obj) == arm]
                    at = held[0]
                    width = self.nominal_jaw[at, a]
                    if width >= FINGER - 0.0001:
                        continue
                    # A closing drive must preload the contact surfaces after seating.
                    overtravel = 0.010 if kind in ("boat", "beaker", "dish", "funnel", "stopper") else 0.006
                    if kind == "spoon":
                        overtravel = 0.003
                    offset = np.array(SEATING.get(kind, (0, 0, 0)))
                    if self.kinds.get("spoon") == "spoon" and kind == "boat":
                        offset = np.zeros(3)
                    for i in range(first, last):
                        jaw = self.nominal_jaw[i, a]
                        f = np.clip((FINGER - jaw) / (FINGER - width), 0, 1)
                        if self.states[i]["grasped_by"].get(obj) == arm or obj == name:
                            self.goal_jaw[i, a] = max(0, jaw - f * overtravel)
                            if kind == "bar":
                                self.goal_jaw[i,a] = min(.018,self.goal_jaw[i,a])
                            self.goal_p[i, a] += Rotation.from_quat(self.states[i]["poses"][obj][1]).apply(offset) * f
        # Confirm release during the final verification dwell.
        self.goal_jaw[[s["phase"] == "settle" for s in self.states]] = FINGER

    def _precision_grasps(self, metadata):
        # These grips use the narrow part of a vessel or a single wall. Closing
        # from a pre-shaped aperture avoids nudging a fine tool out of its stand.
        fixtures = "oven" in self.kinds
        templates = {
            "funnel": ((.044,-.010,.107),(0,32,90),.001,.015),
            "rod": ((.010,0,.003615),(0,2,90),.0004,.014),
            "test_tube": ((0,0,.091),(0,16,90),.007,.022),
            "centrifuge_tube": ((0,0,.129),(0,38,90),.009,.024),
            "stopper": ((0,0,.024),(0,15,180),.017,.035),
            "dish": ((.043,-.012,.019),(0,52,90),.001,.014),
        }
        if "stopper" in self.kinds:
            templates["bottle"]=((0,0,.117),(0,0,90),.015,.037)
        if fixtures:
            templates["flask"]=((0,0,.132),(0,0,90),.016,.033)
            templates["beaker"]=((.043,-.012,.099),(0,5,90),.001,.013)
        for a,arm in enumerate(ARMS):
            sequence=[next((k for k,h in s["grasped_by"].items() if h==arm),None) for s in self.states]
            i=0
            while i<len(sequence):
                name=sequence[i]
                if not name or self.kinds[name] not in templates:
                    i+=1
                    continue
                lo=i
                while i<len(sequence) and sequence[i]==name:
                    i+=1
                hi=i-1
                point,euler,closed,opened=templates[self.kinds[name]]
                init=lo-1
                pos,quat=self.states[init]["poses"][name]
                obj=Rotation.from_quat(quat)
                rot=Rotation.from_euler("xyz",euler,degrees=True)
                # The tube cap is perpendicular to the shaft even in a tilted rotor slot.
                rotor_pick=self.kinds[name]=="centrifuge_tube" and obj.apply([0,0,1])[2]<.985
                if self.kinds[name]=="centrifuge_tube":
                    top=Rotation.from_euler("xyz",(0,86,0),degrees=True)
                    rot=obj*(top if rotor_pick else rot)
                local_rot=obj.inv()*rot
                tube=self.kinds[name]=="centrifuge_tube"
                end_origin=np.array(self.states[hi]["poses"][name][0])
                end_axis=Rotation.from_quat(self.states[hi]["poses"][name][1]).apply([0,0,1])
                def grip(j):
                    xyz,q=self.states[j]["poses"][name]
                    o=Rotation.from_quat(q)
                    r=o*local_rot
                    aim=np.asarray(xyz)
                    if tube and j>lo+10 and np.linalg.norm(aim-end_origin)<.037:
                        h=np.dot(aim-end_origin,end_axis)
                        aim=aim+end_axis*max(0.,(.016 if rotor_pick else .031)-h)
                        self.seating[j,name]=aim
                    return aim+o.apply(point)-r.apply([.015,0,0]),r
                start=next(e["first_frame"] for e in metadata["events"] if e["first_frame"]<=init<=e["last_frame"])
                if hi+1 < len(sequence) and sequence[hi+1] is None:
                    last=next((e["last_frame"] for e in metadata["events"] if e["first_frame"]<=hi+1<=e["last_frame"]),min(hi+14,len(sequence)-1))
                else:
                    last=hi
                p,r=grip(init)
                home=self.goal_p[start-1,a].copy(),Rotation.from_quat(self.goal_q[start-1,a])
                back=r.apply([.085,0,0])
                points=[(0,home,self.goal_jaw[start-1,a])]
                oven=np.array(self.states[0]["poses"]["oven"][0]) if fixtures else None
                def oven_route(at, entering):
                    inside=abs(at[0]-oven[0])<.15 and abs(at[1]-oven[1])<.16 and at[2]>oven[2]+.14
                    high=oven[2]+.405
                    if inside:
                        front=[oven[0]+.112,oven[1]-.312,at[2]]
                        route=[[*front[:2],high],front,[oven[0]+.074,oven[1]-.225,at[2]],
                               [at[0],oven[1]-.178,at[2]]]
                    else:
                        pre=at-r.apply([.080,0,0])
                        route=[[*pre[:1],oven[1]-.36,high],[*pre[:2],high],pre]
                    return [np.array(q) for q in (route if entering else route[::-1])]
                if fixtures and arm=="right":
                    way=oven_route(p,True)
                    points.extend((t,(q,r),opened) for t,q in zip(np.linspace(.20,.62,len(way)),way))
                elif rotor_pick:
                    pre=p+r.apply([-.071,0,0])
                    high=max(pre[2]+.045,1.035)
                    points.extend([(.20,(np.array([*home[0][:2],high]),r),opened),
                                   (.46,(np.array([*pre[:2],high]),r),opened),(.66,(pre,r),opened)])
                else:
                    points.append((.48,(p-back,r),opened))
                points.extend([(.81,(p,r),opened),(1,(p,r),closed)])
                self._waypoints(start,init,a,points)
                for j in range(lo,hi+1):
                    p,r=grip(j)
                    self.goal_p[j,a]=p
                    self.goal_q[j,a]=r.as_quat()
                    self.goal_jaw[j,a]=closed
                if last>hi+1:
                    p,r=grip(hi)
                    retreat=r.apply([.085,0,0])
                    end_home=np.array(self.states[last]["arms"][arm][0]),Rotation.from_quat(self.states[last]["arms"][arm][1])
                    points=[(0,(p,r),closed),(.20,(p,r),opened)]
                    if fixtures and arm=="right":
                        way=oven_route(p,False)
                        points.extend((t,(q,r),opened) for t,q in zip(np.linspace(.37,.85,len(way)),way))
                    else:
                        points.append((.65,(p-retreat,r),opened))
                    points.append((1,end_home,FINGER))
                    self._waypoints(hi+1,last,a,points)

    def _turn(self, event, action):
        _, name, part, target, hand, _ = action
        a = ARMS.index(hand)
        axis = np.array([1., 0, 0]) if part == "Valve" else np.array([0., 1, 0])
        center = np.array(self.states[0]["poses"][name][0]) + (
            np.array([0.004, 0, 0.254]) if part == "Valve" else np.array([0.115, -0.197, 0.306])
        )
        first, last = event["first_frame"], event["last_frame"]
        initial = self.states[first-1]["joints"].get(f"{name}/{part}", 0.)
        if part == "Door":
            center = np.array(self.states[0]["poses"][name][0])+[-.164,-.178,.030]
            axis=np.array([0.,0.,1.])
            orient=Rotation.from_euler("xyz",(0,0,90),degrees=True)
            offset=np.array([.286,-.049,.165])
            closed, opened=.002,.014
        elif part == "Valve":
            # Pinch the distal end of the lever from the side. Rolling the
            # gripper about the stem avoids sweeping the fingers through the flask.
            orient = Rotation.from_matrix([[-1,0,0],[0,0,1],[0,1,0]])
            offset = np.array([0.018, -0.026, 0])
            closed, opened = 0.001, 0.012
        else:
            orient = Rotation.from_euler("xyz", (0, 0, 90), degrees=True)
            offset = np.array([0, -0.0065, 0])
            closed, opened = 0.009, 0.028

        def pose(angle, retreat=0.):
            turn = Rotation.from_rotvec(np.deg2rad(angle)*axis)
            r = turn*orient
            return center + turn.apply(offset) - r.apply([0.015+retreat,0,0]), r

        home = self.goal_p[first-1,a], Rotation.from_quat(self.goal_q[first-1,a])
        home_jaw = self.goal_jaw[first-1,a]
        pts = [(0,home,home_jaw), (0.22,pose(initial,.075),opened),
               (0.36,pose(initial),opened), (0.46,pose(initial),closed)]
        for t in np.linspace(0,1,9)[1:]:
            pts.append((0.46+t*0.26,pose(initial+(target-initial)*t),closed))
        pts.extend([(0.79,pose(target),opened), (0.89,pose(target,.075), opened), (1,(np.asarray(self.states[last]["arms"][hand][0]), Rotation.from_quat(self.states[last]["arms"][hand][1])),self.states[last]["arms"][hand][2]*FINGER)])
        self._waypoints(first,last,a,pts)

    def _waypoints(self, first, last, a, pts):
        for (t0,(p0,r0),w0),(t1,(p1,r1),w1) in zip(pts, pts[1:]):
            interp = Slerp([0,1],Rotation.concatenate([r0,r1]))
            for i in range(first,last+1):
                t=(i-first)/(last-first)
                if t0-1e-8 <= t <= t1+1e-8:
                    f=np.clip((t-t0)/(t1-t0),0,1)
                    f=f*f*(3-2*f)
                    self.goal_p[i,a] = p0+(p1-p0)*f
                    self.goal_q[i,a] = interp(f).as_quat()
                    self.goal_jaw[i,a] = w0+(w1-w0)*f

    def timing(self, stride):
        from scene_physics import PHYSICS_HZ
        # Re-time the *executed* whole-body path, including settling before lift and release.
        speed=np.array([.20,.18]+[1.5]*12)
        ticks=np.maximum(stride,np.ceil(np.max(np.abs(np.diff(self.plan,axis=0))/speed,axis=1)*PHYSICS_HZ).astype(int))
        clock=[]
        sample_ticks=[]
        tick=0
        for i in range(len(self.states)):
            sample_ticks.append(tick)
            dwell=0
            if i+1<len(self.states):
                a,b=self.states[i],self.states[i+1]
                if a["grasped_by"]!=b["grasped_by"]:
                    dwell=round(.48*PHYSICS_HZ)
            duration=ticks[i] if i<len(ticks) else stride
            if i+1<len(self.states):
                for name in self.states[i]["grasped_by"]:
                    if self.kinds[name] not in ("centrifuge_tube","test_tube"):
                        continue
                    p0=np.asarray(self.states[i]["poses"][name][0])
                    p1=np.asarray(self.states[i+1]["poses"][name][0])
                    home=np.asarray(self.states[0]["poses"][name][0])
                    final=np.asarray(self.states[-1]["poses"][name][0])
                    if min(np.linalg.norm(p0-home),np.linalg.norm(p0-final))<.13:
                        duration=max(duration,int(np.ceil(PHYSICS_HZ*np.linalg.norm(p1-p0)/.024)))

            clock.extend([float(i)]*dwell)
            clock.extend(i+np.arange(duration)/duration)
            tick+=dwell+duration
        return np.asarray(clock),sample_ticks

    def step(self, t, grips):
        lo = min(int(t), len(self.states)-1)
        hi = min(lo+1, len(self.states)-1)
        f = t-lo
        p = (1-f)*self.goal_p[lo] + f*self.goal_p[hi]
        q0 = self.goal_q[lo]
        q1 = self.goal_q[hi] * np.where(np.sum(q0*self.goal_q[hi],axis=1)>0,1.,-1.)[:,None]
        target_rot = Rotation.from_quat((1-f)*q0 + f*q1)
        jaw = (1-f)*self.goal_jaw[lo] + f*self.goal_jaw[hi]
        poses = self.view._physics_view.get_link_transforms()[0]
        desired = (1-f)*self.plan[lo] + f*self.plan[hi]
        actual = self.robot.get_joint_positions()[self.dofs]
        # Compensate the gravity load in the motor's position loop.
        stiffness = np.array([1.e7]*2+([15.]*3+[6.]*3)*2)
        stiffness[2:] *= 180/np.pi
        gravity = self.view.get_generalized_gravity_forces()[0,self.dofs]
        self.command[self.dofs] = np.clip(desired + gravity/stiffness,*self.bounds)
        for a,arm in enumerate(ARMS):
            idx = self.wrists[arm]
            r = Rotation.from_quat(poses[idx,3:])
            tip = poses[idx,:3]+r.apply(TCP)
            self.details[arm] = [*tip.tolist(),*(p[a]-tip).tolist(),float((target_rot[a]*r.inv()).magnitude())]
            self.command[self.indices[arm][6:]] = jaw[a]
        # Align the actual body to the socket as the real fingers transport it.
        # Approach corrections are relative to the current pose of a displaced part.
        jac = self.view.get_jacobians()[0]
        change=np.zeros(14)
        for a,(arm,side) in enumerate(zip(ARMS,("fl","fr"))):
            focus=self.focus[lo][a]
            if not focus:
                continue
            name,carrying=focus
            # Calibrated weighing already uses fitted shaft and pan frames.
            if name == "spoon" or (name=="boat" and "spoon" in self.kinds):
                continue
            body="/World/Objects/"+name
            if carrying and (side not in grips.attached or grips.attached[side][1]!=body):
                continue
            handle=grips.dc.get_rigid_body(body)
            if handle==grips.api.INVALID_HANDLE:
                continue
            current=grips.dc.get_rigid_body_pose(handle)
            xyz=np.array(current.p)
            p0,q0=self.states[lo]["poses"][name]
            p1,q1=self.states[hi]["poses"][name]
            refpos=(1-f)*self.seating.get((lo,name),np.asarray(p0))+f*self.seating.get((hi,name),np.asarray(p1))
            refquat=(1-f)*np.asarray(q0)+f*np.asarray(q1)*np.sign(np.dot(q0,q1))
            err=(np.asarray(refpos)-xyz)
            if np.linalg.norm(err)>.085:
                continue
            orient=Rotation.from_quat(current.r)
            drot=(Rotation.from_quat(refquat)*orient.inv()).as_rotvec()
            if np.linalg.norm(drot)>.45:
                drot*=.45/np.linalg.norm(drot)
            tip=np.asarray(self.details[arm][:3])
            corr=err+np.cross(drot,tip-xyz)
            axes=jac[self.wrists[arm]-1,3:,self.indices[arm][:6]]
            J=np.vstack((np.cross(axes,tip-poses[self.links[arm],:3]).T,.12*axes.T))
            J=np.column_stack((np.r_[np.eye(2),np.zeros((4,2))],J))
            indices=[0,1,*range(2+6*a,8+6*a)]
            if carrying:
                delta=np.r_[np.clip(corr,-.025,.025),.12*np.clip(drot,-.25,.25)]
                factor=.06
            else:
                # Offset a planned approach by the measured displacement.
                model=Rotation.from_quat(refquat)
                align=orient*model.inv()
                if self.kinds[name] in ("stopper","test_tube","centrifuge_tube","funnel","cylinder","flask","bottle"):
                    u,v=model.apply([0,0,1]),orient.apply([0,0,1])
                    axis=np.cross(u,v);norm=np.linalg.norm(axis)
                    align=Rotation.from_rotvec(axis*np.arctan2(norm,u@v)/max(norm,1.e-10))
                goal=xyz+align.apply(p[a]-refpos)
                rnow=Rotation.from_quat(poses[self.wrists[arm],3:])
                delta=np.r_[np.clip(goal-tip,-.035,.035),.12*np.clip((align*target_rot[a]*rnow.inv()).as_rotvec(),-.25,.25)]
                factor=.085
            if self.fixed_base:J[:,:2]=0.
            change[indices]+=factor*np.linalg.solve(J.T@J+np.diag([.08]*2+[.035]*6)**2,J.T@delta)
        decay=.995 if any(self.focus[lo]) else .92
        self.feedback=np.clip(decay*self.feedback+change,[-.035]*2+[-.23]*12,[.035]*2+[.23]*12)
        if self.fixed_base:self.feedback[:2]=0.
        self.command[self.dofs]=np.clip(self.command[self.dofs]+self.feedback,*self.bounds)
        return self.command
