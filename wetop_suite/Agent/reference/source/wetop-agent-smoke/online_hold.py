"""Submit one private WET-OP run and exercise the controller's measured-position hold."""
import argparse
import ast
import contextlib
import io
import json
import os
import pickle
import subprocess
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
import unicodedata
from urllib.parse import urlsplit

import numpy as np
import requests
from PIL import Image
from genmanip_client import eval_client, reliable_transport
from genmanip_client.extensions.online_client import OnlineEvaluationClient

from eval_artifacts import write_json
from probe import FINGERS, PARTITION, hold_action

PLATFORM = "https://internrobotics.shlab.org.cn/eval"
WORKER = "0"


class WireData(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError(f"Unexpected object type in observation: {module}.{name}")


def configure_sdk():
    # The wire protocol carries plain containers of bytes, lists and array descriptors.
    reader = SimpleNamespace(loads=lambda data: WireData(io.BytesIO(data)).load(),
                             dumps=pickle.dumps, HIGHEST_PROTOCOL=pickle.HIGHEST_PROTOCOL)
    eval_client.pickle = reliable_transport.pickle = reader

    def tensor(metadata):
        shape = metadata["shape"]
        if isinstance(shape, str):
            shape = ast.literal_eval(shape)
        return eval_client.decode_numpy(dict(metadata, shape=shape))
    eval_client.decode_tensor = tensor


def measured_hold(obs):
    joints = np.asarray(obs["state.joints"], dtype=float).reshape(2, 6)
    fingers = np.asarray(obs["state.gripper"], dtype=float).reshape(2, 2)
    targets = np.empty(16)
    for arm in range(2):
        targets[PARTITION[arm]] = joints[arm]
        targets[FINGERS[arm]] = fingers[arm]
    return hold_action(targets)


def save_first_frame(folder, obs):
    keys = sorted(k for k in obs if k.startswith("video."))
    for k in sorted(keys, key=lambda k: "overlook" not in k):
        rgb = np.asarray(obs[k])
        if rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.std() > 1:
            Image.fromarray(rgb).save(folder/"first-frame.png")
            return dict(camera=k, cameras=keys, width=rgb.shape[1], height=rgb.shape[0])
    raise ValueError(f"No readable RGB frame in observation, camera keys={keys}")


def existing_task(platform, uid, requested):
    page = 1
    candidates = []
    categories = {}
    while True:
        payload = {"page_num":page,"page_size":100,"submitter":"","sso_uid":uid}
        listing = platform._post("/api/v1/benchmark/onlineEvaluation/taskList",payload)["data"]
        rows = listing["list"]
        for row in rows:
            benchmark = str(row.get("benchmark_set") or row.get("benchmark_type") or "").lower()
            private = str(row.get("is_public")).lower() in ("0","false")
            state = str(row.get("status","")).strip()
            label = (benchmark,state,"private" if private else "public or unspecified")
            categories[label] = categories.get(label,0)+1
            matches_request = not requested or row["task_id"]==requested
            pending = state.lower() in ("待启动","not started","pending","排队中","queued")
            resumable = requested and state.lower() in ("评测失败","评测超时","incomplete","failed","evaluation timed out")
            if "wet" in benchmark and "op" in benchmark and private and matches_request and (pending or resumable):
                candidates.append((row,bool(resumable)))
        if len(rows)<100 or page>=int(listing.get("total_page") or 1):
            break
        page+=1
    if candidates:
        return candidates[0]
    raise ValueError(f"Task list returned {listing.get('total_count',len(rows))} records; no matching private pending WET-OP task. Groups: {categories}")


def read_platform_token(title="InternVerse 平台 Token · 粘贴完整 API Key 后点确定"):
    for _ in range(3):
        dialog = subprocess.run(["zenity","--password","--title="+title],
                                stdout=subprocess.PIPE,text=True)
        if dialog.returncode:
            raise SystemExit("Token dialog closed without submission")
        token = dialog.stdout.strip().strip("\ufeff\u200b").strip()
        if token.lower().startswith("bearer "):
            token = token[7:].strip()
        if token and all(33 <= ord(ch) <= 126 for ch in token):
            return token
        if not token:
            reason = "输入框为空"
        elif any(unicodedata.category(ch) == "Cf" or ch.isspace() for ch in token):
            reason = "输入中含换行、空白或不可见字符"
        else:
            reason = "输入中含非英文字符"
        print("本地检查："+reason+"，未发送请求。",flush=True)
        title = reason+" · 请粘贴密钥管理中复制的 API Key"
    raise SystemExit("Token input incomplete")


def run(folder, resume, recover=False, known_task=None, existing=False):
    folder.mkdir(parents=True, exist_ok=True)
    record = folder/"receipt.json"
    status = json.loads(record.read_text()) if record.exists() else {}
    if status.get("step_requested"):
        raise ValueError("This receipt already records a hold request")
    if status and not (resume or recover or known_task):
        raise ValueError("There is already a receipt here; specify a new output or resume this task")
    if resume and (not status.get("task_id") or status.get("step_requested")):
        raise ValueError("Cannot resume without a task ID or after a hold request")
    def save(**fields):
        status.update(fields)
        write_json(record, status)
        if "stage" in fields:
            print(fields["stage"],flush=True)

    configure_sdk()
    os.environ["GENMANIP_RESULT_DIR"] = str(folder)
    token = read_platform_token()
    platform = OnlineEvaluationClient(PLATFORM,token,timeout=180)
    endpoint = None
    client = None
    try:
        if existing:
            save(stage="looking_for_existing_private_task",workers=[WORKER])
            selected,restart = existing_task(platform,"",known_task)
            task_id=selected["task_id"]
            save(stage="selected_existing_task",task_id=task_id,previous_status=selected["status"],
                 benchmark=selected.get("benchmark_set"),is_public=0)
            if restart:
                save(stage="resuming_existing_task")
                restarted=platform.create_task(task_id=task_id,is_public=0)
                returned=(restarted.get("data") or {}).get("task_id")
                if returned and returned!=task_id:
                    raise RuntimeError("Unexpected task ID in resume response")
            save(stage="waiting_for_endpoint")
        elif recover or known_task:
            if status.get("step_requested"):
                raise ValueError("A hold was already requested")
            if known_task:
                task_id = known_task
            else:
                save(stage="checking_existing_task")
                result = platform._post("/api/v1/benchmark/onlineEvaluation/taskList",
                                        {"page_num":1,"page_size":100,"submitter":""})
                matches = [r for r in result["data"]["list"] if r.get("model_name")=="Lift2-hold-smoke"]
                if len(matches)!=1:
                    raise ValueError(f"Found {len(matches)} matching jobs; a verified task ID is needed")
                task_id = matches[0]["task_id"]
            save(stage="waiting_for_endpoint",task_id=task_id,error=None)
        elif not resume:
            model_name="Lift2-hold-"+uuid.uuid4().hex[:8]
            save(stage="creating",benchmark="wet_op_bench_test",is_public=0,workers=[WORKER],
                 model_name=model_name,submitter_name="test",submitter_homepage="test")
            try:
                created = platform.create_task(benchmark_set=status["benchmark"],model_name=model_name,
                                               model_type="VLA",is_public=0,submitter_name="test",submitter_homepage="test")
                task_id = created["data"]["task_id"]
            except RuntimeError as exc:
                if not str(exc).startswith("Request failed"):
                    raise
                save(stage="checking_creation_after_connection_error")
                rows=platform._post("/api/v1/benchmark/onlineEvaluation/taskList",
                                    {"page_num":1,"page_size":100,"submitter":"","sso_uid":""})["data"]["list"]
                matches=[r for r in rows if r.get("model_name")==model_name]
                if len(matches)!=1:
                    raise RuntimeError("No unique task returned after submission connection error") from exc
                task_id=matches[0]["task_id"]
            save(stage="waiting_for_endpoint",task_id=task_id)
        task_id = status["task_id"]
        while True:
            ready = platform.ready(task_id)["data"]
            if ready.get("ready") and ready.get("endpoint"):
                break
            time.sleep(10)
        raw_url = ready["endpoint"]
        parsed = urlsplit(raw_url)
        if parsed.scheme!="https" or parsed.hostname not in {"internverse.shlab.org.cn","internrobotics.shlab.org.cn"} or parsed.username or parsed.password:
            raise ValueError(f"Unexpected evaluation endpoint host: {parsed.hostname}")
        endpoint = raw_url.rstrip("/")
        save(stage="connecting",endpoint_host=parsed.hostname)
        client = eval_client.EvalClient(endpoint,worker_ids=[WORKER],run_id=task_id,token=token,
                                        save_result=False,save_process=False,verbose=False,
                                        request_timeout=25,recovery_timeout=180)
        capability=requests.get(endpoint+"/request_protocol",headers=client._build_headers(),
                                params=client._build_params(),timeout=30)
        if capability.status_code in (404,405):
            # Earlier official GenManip servers accept the same payload directly.
            def post_once(operation,payload,timeout):
                return requests.post(endpoint+"/"+operation,data=payload,headers=client._build_headers(),
                                     params=client._build_params(),timeout=timeout)
            client._post_operation=post_once
            save(transport="single POST")
        save(stage="resetting")
        first = client.reset()[WORKER]["obs"]
        frame = save_first_frame(folder, first)
        action = measured_hold(first)
        before = int(first["timestep"])
        save(stage="sending_hold",frame=frame,episode=first.get("episode_id"),instruction=first.get("instruction"),
             robot=first.get("robot_id"),initial_timestep=before,action=action,step_requested=True)
        result, done = client.step({WORKER:action})
        worker = result[WORKER]
        after = worker.get("obs")
        if worker.get("lock_lost") or not after or after.get("episode_id")!=first.get("episode_id") or int(after["timestep"])<=before:
            raise RuntimeError("Missing advancing same-episode observation after the hold")
        dj = np.asarray(after["state.joints"])-first["state.joints"]
        dg = np.asarray(after["state.gripper"])-first["state.gripper"]
        save(stage="hold_confirmed",next_timestep=int(after["timestep"]),done=bool(done),
             max_joint_change_rad=float(np.abs(dj).max()),max_finger_change_mm=float(1000*np.abs(dg).max()))
    except Exception as exc:
        safe_error=str(exc).replace(token,"[redacted]")[:420]
        save(error=safe_error)
        raise SystemExit(safe_error) from None
    finally:
        if client is not None:
            with contextlib.suppress(Exception):
                client.close()
                save(worker_closed=True)
        if endpoint and not existing:
            try:
                platform.stop(endpoint,status["task_id"])
                save(task_stopped=True)
            except Exception as exc:
                save(stop_error=str(exc).replace(token,"[redacted]")[:200])
        platform.session.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--recover",action="store_true")
    parser.add_argument("--task-id")
    parser.add_argument("--existing",action="store_true")
    args=parser.parse_args()
    run(args.output.resolve(),args.resume,args.recover,args.task_id,args.existing)
