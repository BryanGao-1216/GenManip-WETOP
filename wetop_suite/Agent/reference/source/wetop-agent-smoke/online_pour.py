"""Run one private WET-OP pour episode and capture four synchronized native RGB streams."""
import argparse
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
import requests

from buycode_smoke import prompt_key
from genmanip_client import eval_client
from genmanip_client.extensions.online_client import OnlineEvaluationClient
from online_hold import PLATFORM, WORKER, configure_sdk, measured_hold, read_platform_token
from wetop_cameras import CAMERAS
from online_pour_policy import ARMS, INSTRUCTION, TICKS, VIEWS, OnlineMasks, Policy, action_sequence, append, compact, frame, measured, save_jpeg, small_views

HERE = Path(__file__).resolve().parent
CAPTURE_TICKS = 5


def write(path, value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def plain(value):
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,np.generic): return value.item()
    if isinstance(value,dict): return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return [plain(v) for v in value]
    return value


def record_frame(folder, obs):
    tick=int(obs['timestep'])
    for v in VIEWS:
        save_jpeg(folder/'rgb'/v/f'{tick:06}.jpg', frame(obs,v),quality=94)
    row=dict(tick=tick,wrists=measured(obs),joints=plain(obs['state.joints']),
             base=plain(obs['state.base']),files={v:f'rgb/{v}/{tick:06}.jpg' for v in VIEWS})
    append(folder/'frames.jsonl',row)


def render(folder):
    index=folder/'frames.jsonl'
    if not index.exists(): return {}
    records=[json.loads(row) for row in index.read_text().splitlines()]
    if not records: return {}
    out={}
    for v in VIEWS:
        # Every source frame came from the remote worker. Nominal playback uses the
        # published 120 Hz validation physics clock; frames.jsonl is the native tick index.
        destination=folder/f'{v}.mp4'
        temp=folder/f'{v}.partial.mp4'
        cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-threads','1','-f','image2pipe',
             '-framerate',str(120//CAPTURE_TICKS),'-vcodec','mjpeg','-i','pipe:0','-an','-vf','format=yuv420p',
             '-c:v','libx264','-threads','2','-crf','18','-preset','fast','-movflags','+faststart',str(temp)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for row in records:
                proc.stdin.write((folder/row['files'][v]).read_bytes())
            proc.stdin.close()
            if proc.wait()!=0: raise RuntimeError(f'ffmpeg failed for {v}')
        temp.replace(destination)
        probe=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
            'stream=width,height,nb_frames,avg_frame_rate,duration','-of','json',str(destination)],text=True)
        check=json.loads(probe)['streams'][0]
        if int(check['nb_frames'])!=len(records): raise RuntimeError(f'Encoded frame count mismatch: {v}')
        out[v]=dict(file=destination.name,**check)
    write(folder/'videos.json',dict(streams=out,frames_per_view=len(records),first_tick=records[0]['tick'],
        last_tick=records[-1]['tick'],capture_stride=CAPTURE_TICKS,playback_fps=120//CAPTURE_TICKS,
        timing='24 fps playback using the nominal 120 Hz validation clock; use frames.jsonl for source timesteps.'))
    return out


def platform_login(title=None):
    for i in range(3):
        token=read_platform_token(title) if title else read_platform_token()
        platform=OnlineEvaluationClient(PLATFORM,token,timeout=110)
        try:
            for attempt in range(3):
                try:
                    platform._post('/api/v1/benchmark/onlineEvaluation/taskList',{'page_num':1,'page_size':1,'sso_uid':'','submitter':''})
                    break
                except RuntimeError as exc:
                    if 'Request failed' not in str(exc) or attempt==2: raise
                    time.sleep(2)
            return token,platform
        except RuntimeError as exc:
            msg=str(exc).replace(token,'[redacted]')[:140]
            platform.session.close()
            if i==2 or not any(s in msg.lower() for s in ('401','403','token','登录','认证','鉴权','无效')):
                raise RuntimeError(msg) from None
            print('平台 Token 未通过，重新打开密码框。',flush=True)


def new_private_task(platform, name):
    try:
        data=platform.create_task(model_name=name,model_type='VLA',benchmark_set='wet_op_bench_test',
                                  submitter_name='test',submitter_homepage='test',is_public=0)
        return data['data']['task_id']
    except RuntimeError as exc:
        if not str(exc).startswith('Request failed'): raise
        for delay in (2,6,12):
            time.sleep(delay)
            rows=platform._post('/api/v1/benchmark/onlineEvaluation/taskList',
                                {'page_num':1,'page_size':100,'sso_uid':'','submitter':''})['data']['list']
            found=[r for r in rows if r.get('model_name')==name]
            if len(found)==1: return found[0]['task_id']
        raise RuntimeError(f'Cannot reconcile creation of {name} after connection error') from None


def wait_endpoint(platform,task_id):
    failures=0
    while True:
        try:
            data=platform.ready(task_id)['data']
            failures=0
        except RuntimeError as exc:
            failures += 1
            if failures>=8 or not any(s in str(exc) for s in ('Request failed','502','503','504')): raise
            time.sleep(10)
            continue
        if data.get('ready') and data.get('endpoint'):
            raw=data['endpoint']; p=urlsplit(raw)
            if p.scheme!='https' or p.hostname not in ('internverse.shlab.org.cn','internrobotics.shlab.org.cn') or p.username or p.password:
                raise ValueError('Unexpected platform evaluation endpoint')
            return raw.rstrip('/')
        time.sleep(8)


def initial_pixels(folder,obs, *, wait=False):
    directory=folder/'initial'
    directory.mkdir()
    for v,rgb in small_views(obs).items():
        if not cv2.imwrite(str(directory/f'{v}.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):
            raise OSError('Cannot save reset frame')
    seed=folder/'initial-points.json'
    if wait:
        print('Reset RGB ready for local SAM point initialization',flush=True)
        while not seed.is_file(): time.sleep(.8)
    if not seed.is_file():
        return {}
    pts=json.loads(seed.read_text())
    for v in VIEWS:
        for o in ('flask','cylinder'):
            xy=pts[v].get(o)
            if xy is not None and not (len(xy)==2 and all(type(i) is int for i in xy) and 0<=xy[0]<640 and 0<=xy[1]<480):
                raise ValueError(f'Invalid positive pixel for {v}/{o}')
    return pts


def episode_loop(folder,client,policy,save, *, wait_for_points=False):
    reset=client.reset()[WORKER]
    obs=reset['obs']
    ep=obs['episode_id']
    if ('pour_flask_to_cylinder' not in ep or obs['robot_id']!='manip/lift2/R5a' or int(obs['timestep'])!=0):
        raise ValueError(f'Platform assigned a different task or robot: {ep}, {obs.get("robot_id")}')
    if any(min(frame(obs,v).shape[:2])<32 or frame(obs,v).std()<1 for v in VIEWS):
        raise ValueError('Missing/constant reset camera')
    record_frame(folder,obs)
    save(stage='initializing_sam',episode=ep,instruction=obs['instruction'],robot=obs['robot_id'],
         cameras={v:list(frame(obs,v).shape[:2][::-1]) for v in VIEWS},initial_state=measured(obs),
         observed_keys=sorted(obs),initial_tick=0)
    policy.sam.initial_points=initial_pixels(folder,obs,wait=wait_for_points)
    locked=None
    counter=0
    while True:
        start=int(obs['timestep'])
        if locked is None:
            save(stage='inferring',last_rgb_tick=start,decisions=counter)
            action,targets=policy.choose(obs)
            counter+=1
            if action['stop']:
                locked=measured_hold(obs)
                save(stop_decision=dict(tick=start,reason=action['reason']))
            else:
                commands=action_sequence(policy.state,targets)
        if locked is not None:
            commands=[locked]*TICKS
        for offset in range(0,TICKS,CAPTURE_TICKS):
            chunk=commands[offset:offset+CAPTURE_TICKS]; before=int(obs['timestep']); old_count=client.step_count
            append(folder/'actions.jsonl',dict(event='request',decision=counter,start_tick=before,
                   worker=WORKER,commands=chunk))
            rows,done=client.step_chunk([{WORKER:cmd} for cmd in chunk])
            worker=rows[WORKER]; new=worker.get('obs'); executed=int(client.step_count-old_count)
            same=bool(new and new.get('episode_id')==ep and int(new.get('timestep',-1))>before)
            ack=dict(event='ack',decision=counter,start_tick=before,executed=executed,
                     observed_tick=int(new['timestep']) if same else None,
                     metric=plain(worker.get('metric')),episode_result=plain(worker.get('episode_result')),
                     suite_done=bool(done),lock_lost=bool(worker.get('lock_lost')))
            if same:
                record_frame(folder,new)
                ack['measured_end']=measured(new)
                if int(new['timestep'])!=before+executed:
                    raise RuntimeError('Native readback and executed tick count disagree')
            append(folder/'actions.jsonl',ack)
            if ack['lock_lost']: raise RuntimeError('Platform lost the lock for this episode')
            switched=bool(new and new.get('episode_id') and new['episode_id']!=ep)
            terminal=done or switched or worker.get('episode_result') is not None or (worker.get('metric') is not None and new is None)
            if terminal:
                official=dict(episode=ep,ticks_executed=before+executed,last_image_tick=before+executed if same else before,
                              source='WET-OP online worker',suite_done=bool(done),worker_switched_episode=switched,
                              metric=ack['metric'],episode_result=ack['episode_result'])
                write(folder/'official-result.json',official)
                save(stage='episode_ended',official_terminal=True,decisions=counter,ticks=before+executed,
                     last_rgb_tick=official['last_image_tick'],api_calls=policy.planner.calls,usage=policy.planner.usage)
                return
            if not same or executed!=len(chunk): raise RuntimeError('Missing advancing same-episode feedback')
            obs=new
        if locked is None:
            policy.history.append(dict(from_tick=start,to_tick=int(obs['timestep']),left=action['left'],right=action['right'],
                                       reason=action['reason'][:320],measured_after=measured(obs)))
        save(stage='acting' if locked is None else 'holding_until_terminal',decisions=counter,last_rgb_tick=int(obs['timestep']),
             api_calls=policy.planner.calls,usage=policy.planner.usage)
        if counter%5==0 and locked is None: print('Tick',obs['timestep'],'decisions',counter,flush=True)


def run(folder, *, wait_for_points=False):
    folder.mkdir(parents=True,exist_ok=False)
    for v in VIEWS: (folder/'rgb'/v).mkdir(parents=True)
    stage={}
    def save(**fields):
        stage.update(fields); write(folder/'receipt.json',stage)
    skill=Path.home()/'.codex/skills/wetop-lift2-body/SKILL.md'
    demo=HERE/'training-demo-000000/context-note.txt'
    note=demo.read_text().strip()
    if json.loads((demo.parent/'buycode-study.json').read_text())['study']['context_note'].strip()!=note:
        raise ValueError('Stored demonstration note differs from BuyCode study')
    shutil.copyfile(skill,folder/'body-skill.md'); shutil.copyfile(demo,folder/'demo-note.txt')
    instructions=INSTRUCTION+'\n## Body skill\n'+skill.read_text()+'\n## Operation note from the training trajectory\n'+note
    (folder/'instructions.txt').write_text(instructions)
    name='Lift2-pour-'+uuid.uuid4().hex[:8]
    save(stage='checking_sam',private=True,workers=[WORKER],name=name,benchmark='wet_op_bench_test',model='gpt-6-astra',camera_names=dict(CAMERAS),
         provider='api.buycode.tech',effort='high',sam='local SAM 3, RGB points and mask tracking',
         skill_sha256=hashlib.sha256(skill.read_bytes()).hexdigest(),note_sha256=hashlib.sha256(demo.read_bytes()).hexdigest(),
         decision_ticks=TICKS,capture_ticks=CAPTURE_TICKS)
    configure_sdk(); cv2.setNumThreads(1)
    os.environ['GENMANIP_RESULT_DIR']=str(folder)
    sam=OnlineMasks(folder); client=platform=endpoint=policy=None; token=key=''
    try:
        save(stage='awaiting_platform_token'); token,platform=platform_login()
        save(stage='awaiting_buycode_key'); key=prompt_key('BuyCode API Key · WET-OP 私有在线倒液 · high')
        policy=Policy(folder,key,sam,instructions)
        save(stage='creating'); task_id=new_private_task(platform,name)
        save(stage='waiting_for_endpoint',task_id=task_id)
        endpoint=wait_endpoint(platform,task_id)
        save(stage='connecting',endpoint_host=urlsplit(endpoint).hostname)
        client=eval_client.EvalClient(endpoint,worker_ids=[WORKER],run_id=task_id,token=token,
                    save_result=False,save_process=False,verbose=False,request_timeout=30,recovery_timeout=240,
                    step_timeout=100,reset_timeout=360)
        capability=requests.get(endpoint+'/request_protocol',headers=client._build_headers(),params=client._build_params(),timeout=30)
        if capability.status_code in (404,405):
            def post_once(operation,payload,timeout):
                return requests.post(endpoint+'/'+operation,data=payload,headers=client._build_headers(),
                                     params=client._build_params(),timeout=timeout)
            client._post_operation=post_once
            save(transport='official legacy single dispatch')
        else:
            capability.raise_for_status(); save(transport='genmanip-replay-v1')
        save(stage='resetting'); episode_loop(folder,client,policy,save,wait_for_points=wait_for_points)
    except (Exception,SystemExit) as exc:
        msg=str(exc)
        for secret in (token,key,policy.planner.key if policy else ''):
            if secret: msg=msg.replace(secret,'[redacted]')
        save(stage='interrupted',failed_stage=stage.get('stage'),error_type=type(exc).__name__,error=msg[:420]); print(msg[:420],flush=True)
    finally:
        if client:
            try: client.close(); save(worker_closed=True)
            except Exception: save(worker_closed=False)
        if endpoint and platform:
            for attempt in range(3):
                try: platform.stop(endpoint,task_id); save(task_stopped=True); break
                except Exception:
                    if attempt==2: save(task_stopped=False)
                    else: time.sleep(3)
        if platform: platform.session.close()
        sam.close()
        if policy: save(api_calls=policy.planner.calls,usage=policy.planner.usage)
        videos=render(folder)
        save(video_streams=len(videos))
    return 0 if stage.get('official_terminal') else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path); parser.add_argument('--render-only',action='store_true')
    parser.add_argument('--wait-for-initial-points',action='store_true',help='Wait for manual clicks on the reset previews')
    args=parser.parse_args()
    if args.render_only: render(args.output.resolve())
    else: raise SystemExit(run(args.output.resolve(),wait_for_points=args.wait_for_initial_points))
