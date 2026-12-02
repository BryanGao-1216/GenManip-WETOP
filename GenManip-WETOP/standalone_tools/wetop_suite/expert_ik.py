"""Bounded Lift2 whole-body IK with a continuous posture and a parked idle arm."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from robot import TCP, fk, load_urdf


def joint_plan(path, bases, goal_p, goal_q, home, reference, engaged, base_path):
    chain = load_urdf(path)
    offsets = np.array([joint[0] for joint in chain])
    mounts = [joint[1].as_matrix() for joint in chain]
    axes = np.array([joint[2] for joint in chain])
    cross = np.array([np.cross(np.eye(3), v) for v in axes])
    square = cross @ cross
    bounds = np.array([j[-2:] for j in chain])
    bound = np.vstack(([-.52,.52],[-.16,.080],bounds,bounds)).T
    pos, basis = zip(*bases)
    eye = np.eye(3)
    park_pos=[]
    park_rot=[]
    for a in range(2):
        end,rot=fk(chain,[.8 if a==0 else -.8,.4,.5,1.1,0.,0.])[-1]
        park_pos.append(pos[a]+basis[a]@(end+rot.apply(TCP)))
        park_rot.append(Rotation.from_matrix(basis[a])*rot)
    n = len(goal_p)
    result = np.empty((n,14))
    old = np.r_[0,0,reference[0]]
    prior = old.copy()
    smooth = np.array([.016,.022]+[.002]*12)
    posture = np.array([.022,.040]+[.0008]*12)
    for i,(targets,quats) in enumerate(zip(goal_p,goal_q)):
        if i and np.array_equal(targets,goal_p[i-1]) and np.array_equal(quats,goal_q[i-1]):
            result[i] = old
            continue
        goal_r = Rotation.from_quat(quats)
        activity = np.clip(np.linalg.norm(targets-home,axis=1)/.10,0,1)
        # Park the second hand behind and above tabletop objects during base travel.
        activity=np.maximum(activity,engaged[i])
        weights=(1-activity)*activity[::-1]
        target=targets+(np.array(park_pos)-home)*weights[:,None]
        goal_r=Rotation.concatenate([Rotation.from_rotvec((park_rot[a]*goal_r[a].inv()).as_rotvec()*weights[a])*goal_r[a] for a in range(2)])
        prior[2:] = reference[i]
        seed = old
        last = None
        def evaluate(x):
            nonlocal last
            if last is not None and np.array_equal(last[0],x):
                return last[1:]
            err = np.empty(12)
            jac = np.zeros((12,14))
            base = np.r_[x[:2],0]
            for a in range(2):
                idx = 2+6*a
                q = x[idx:idx+6]
                turns = (eye + np.sin(q)[:,None,None]*cross + (1-np.cos(q))[:,None,None]*square)
                turns = mounts @ turns
                p,r = pos[a].copy(),basis[a]
                centers = np.empty((6,3))
                dirs = np.empty((6,3))
                for j in range(6):
                    p = p+r@offsets[j]
                    r = r@turns[j]
                    centers[j], dirs[j] = p, r@axes[j]
                tip = p + r@TCP
                u = slice(6*a,6*a+3); v=slice(6*a+3,6*a+6)
                err[u] = tip + activity[a]*base - target[a]
                rotation_error = (Rotation.from_matrix(r)*goal_r[a].inv()).as_rotvec()
                err[v] = .12*rotation_error
                jac[u,:2] = eye[:,:2]*activity[a]
                jac[u,idx:idx+6] = np.cross(dirs,tip-centers).T
                angle = np.linalg.norm(rotation_error)
                skew = np.cross(np.eye(3),rotation_error)
                coef = (1-angle*.5/np.tan(angle*.5))/angle**2 if angle>1.e-5 else 1./12.
                jac[v,idx:idx+6] = .12*(eye-.5*skew+coef*skew@skew)@dirs.T
            residual = np.r_[err, (x-old)*smooth, (x-prior)*posture]
            derivative = np.vstack((jac, np.diag(smooth), np.diag(posture)))
            last = (x.copy(),residual,derivative)
            return residual,derivative

        local_bound=bound
        if base_path is not None:
            local_bound=bound.copy()
            local_bound[:,:2]=base_path[i]+np.array([[-1.e-5],[1.e-5]])
        def solve(x):
            return least_squares(lambda z:evaluate(z)[0],np.clip(x,*local_bound),bounds=local_bound,
                                 jac=lambda z:evaluate(z)[1],max_nfev=28,gtol=3e-6,ftol=1e-5)
        solution = solve(seed)
        if np.linalg.norm(solution.fun[:12]) > .018:
            for seed in (np.r_[old[:2],reference[i]], np.zeros(14)):
                alternative=solve(seed)
                if alternative.cost < .72*solution.cost:
                    solution=alternative
                if np.linalg.norm(solution.fun[:12])<.007:
                    break
        old = solution.x
        result[i] = old
    return result
