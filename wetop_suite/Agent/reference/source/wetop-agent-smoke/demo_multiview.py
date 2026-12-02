"""Prepare a time-aligned sample of the operator's four videos, then study it once."""
import argparse
import base64
import hashlib
import json
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path

from PIL import Image, ImageDraw

VIEWS = ("overlook","top","left","right")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


@contextmanager
def decode_selected(path, frames):
    select = "select="+"+".join(f"eq(n\\,{f})" for f in frames)
    proc = subprocess.Popen(["ffmpeg","-nostdin","-v","error","-xerror","-threads","2","-i",str(path),
        "-map","0:v:0","-vf",select,"-vsync","0","-threads","1","-f","rawvideo","-pix_fmt","rgb24","pipe:1"],
        stdout=subprocess.PIPE)
    try:
        yield proc.stdout
        if proc.wait() != 0:
            raise ValueError(f"Video decoding failed for {path.name}")
    finally:
        proc.stdout.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait()


def prepare(source, output, *, interval_s=4, dense_windows=()):
    import numpy as np
    import pyarrow.parquet as pq
    from scipy.spatial.transform import Rotation

    trajectory = source/"episode_000000.parquet"
    paths = [source/(view+".mp4") for view in VIEWS]
    table = pq.read_table(trajectory,columns=["timestamp","frame_index","episode_index","state.ee_pose",
                                              "state.gripper","action.gripper"])
    col = lambda k: np.asarray(table[k].to_pylist())
    time = col("timestamp")
    n = len(time)
    if (n < 2 or not np.array_equal(col("frame_index"),np.arange(n)) or np.unique(col("episode_index")).tolist() != [0]
            or not np.isfinite(time).all() or not (np.diff(time)>0).all()):
        raise ValueError("Invalid episode time/index sequence")
    errors = {}
    for name,path in zip(VIEWS,paths):
        meta=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_frames",
            "-show_entries","frame=best_effort_timestamp_time:stream=width,height","-of","json",str(path)]))
        pts=[float(row["best_effort_timestamp_time"]) for row in meta["frames"]]
        if len(pts)!=n or meta["streams"][0]["width"]!=640 or meta["streams"][0]["height"]!=480:
            raise ValueError(f"Unexpected dimensions or frame count in {name}")
        errors[name]=float(np.max(np.abs(time-pts)))
        if errors[name]>.001:
            raise ValueError(f"Robot and {name} are out of sync")
    fps = float((n-1)/(time[-1]-time[0]))
    wrists = col("state.ee_pose").reshape(n,2,7)
    opening = col("state.gripper").reshape(n,2,2).mean(axis=2)/.044
    command = col("action.gripper").reshape(n,2,2).mean(axis=2)/.044
    stride,half_second = round(interval_s*fps),round(.5*fps)
    if stride < 1:
        raise ValueError("Sampling interval is shorter than a video frame")
    regular = set(range(0,n,stride))|{n-1}
    events = set()
    for start, stop in dense_windows:
        if not 0 <= start < stop <= time[-1]:
            raise ValueError("Invalid time window for denser demonstration sampling")
        events.update(range(round(start*fps),round(stop*fps)+1,round(fps)))
    for k in np.where(np.any(np.diff(command>.5,axis=0),axis=1))[0]+1:
        events.update(int(np.clip(k+d,0,n-1)) for d in (-half_second,0,half_second))
    for arm in range(2):
        rotations=Rotation.from_quat(wrists[:,arm,3:][:,[1,2,3,0]])
        events.add(int(np.argmax((rotations*rotations[0].inv()).magnitude())))
        events.add(int(np.argmax((rotations[1:]*rotations[:-1].inv()).magnitude()))+1)
    frames=sorted(regular|events)
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("Output already contains prepared inputs")
    index=dict(source=str(source.resolve()),source_sha256={p.name:digest(p) for p in [trajectory,*paths]},
               available_frames=n,fps=fps,last_timestamp_s=float(time[-1]),max_sync_error_s=errors,
               frame_indices=frames,views=list(VIEWS),regular_stride=stride,dense_windows_s=list(dense_windows),
               additional_event_frames=sorted(events-regular),
               sheets=[],readings=[])
    with ExitStack() as stack:
        streams=[stack.enter_context(decode_selected(p,frames)) for p in paths]
        for i,k in enumerate(frames):
            row=i%4
            if row==0:
                rows=min(4,len(frames)-i)
                sheet=Image.new("RGB",(1152,rows*234),"#1b2228")
                labels=ImageDraw.Draw(sheet)
            for j,(view,s) in enumerate(zip(VIEWS,streams)):
                data=s.read(640*480*3)
                if len(data)!=640*480*3:
                    raise ValueError(f"Missing selected frame {k} of {view}")
                img=Image.frombytes("RGB",(640,480),data)
                x,y=j*288,row*234
                labels.text((x+4,y+1),f"{view}  f{k}  {time[k]:.2f}s",fill="white")
                sheet.paste(img.resize((288,216),Image.Resampling.LANCZOS),(x,y+18))
            if row==3 or i==len(frames)-1:
                path=output/f"frames-{frames[i-row]:04}-{k:04}.jpg"
                sheet.save(path,quality=91)
                index["sheets"].append(dict(image=path.name,frames=frames[i-row:i+1],sha256=digest(path)))
            index["readings"].append(dict(frame=k,seconds=round(float(time[k]),3),
                wrist_xyz_mm=np.round(wrists[k,:,:3]*1000,1).tolist(),wrist_wxyz=np.round(wrists[k,:,3:],4).tolist(),
                opening=np.round(opening[k],3).tolist(),opening_goal=np.round(command[k],3).tolist()))
        if any(s.read(1) for s in streams):
            raise ValueError("More decoded frames than selected")
    write(output/"alignment.json",index)
    print(f"{len(frames)}/{n} synced time points, {len(frames)*4} camera frames, {len(index['sheets'])} sheets.")


STUDY="""Study a sampled operator demonstration for the subsequent live Lift2/R5a two-arm pouring task.
Each sheet's ROW is one labelled simultaneous observation; columns are overlook, top, left and right.
Rows and sheets progress in chronological order. There are gaps between samples; discuss visible changes
and mark any inference. Robot readings list left arm then right arm; XYZ millimetres and wxyz are in
SEPARATE arm bases. Opening measurements and commands are normalized (0 closed). Left and right are
wrist views and move with their respective hands. Compare fingertips, grasped regions, vessel rims,
aperture and visible blue liquid across views and time. Identify which hand holds which vessel and in
what order, approach, closing, support/transport, rim alignment, changing tilt, any actual visible
transfer, re-uprighting, placement and release. Do not assume that the operator passed a benchmark, that
a commanded opening is achieved, or that an occluded liquid stream can be measured. No hidden forces,
particle counts or benchmark score are provided. Turn observations into live visual checks, not a fixed
coordinate or time trace. Return a single JSON object in concise Chinese with "observations" (up to 9
ordered entries of {"frames":[integer sample indices],"finding":"..."}), "rules" (up to 7 entries of
{"frames":[integer sample indices],"when":"...","action":"...","check":"..."}), "limits" (a list) and
"context_note" (a short paragraph). Every cited frame must be one of the supplied original indices.
Do not output a live command."""

POUR_FOCUS = """The operator wants particular attention to receiver tilt and successful entry of liquid.
Compare before, during and after visible transfer. Cite sampled frame indices separately for the
right hand tilting and then steadying the receiving cylinder, the relative height and horizontal
overlap of the source pouring edge and the cylinder opening, liquid movement into the cylinder,
and the return to upright. Track a visible lip across rotation: how do wrist translation and
rotation combine to hold the pouring edge over the moving opening? Describe how to check direction
and clearance in two live views, when to pause or change position, and what evidence confirms
that liquid stays in the receiver. Separate measured wrist angles from visually inferred vessel tilt.
If a gap, a flow path, capacity or angle cannot be resolved, say so. Use your frame-referenced
observations to guide a subsequent live program for this task."""


def live_study_context(study_path):
    doc = json.loads(study_path.read_text())
    ref = doc["reference_image"]
    image = study_path.parent / ref["file"]
    if digest(image) != ref["sha256"]:
        raise ValueError("The demonstration reference image differs from the reviewed sample")
    return [
        {"role":"user", "content":[
            {"type":"input_text", "text":(
                "Earlier in this session you studied the operator's four-camera demonstration. "
                "These are selected historical reference frames; their cameras and arm-base coordinates "
                "differ from the live worker. Your own study follows. Use it as visual guidance for "
                "receiver tilt and liquid entry. The next observation is the current live reset.")},
            {"type":"input_image", "detail":"high",
             "image_url":"data:image/jpeg;base64," + base64.b64encode(image.read_bytes()).decode("ascii")}]},
        {"role":"assistant", "content":json.dumps(doc["study"], ensure_ascii=False)}
    ]


def reuse_study(path, index, out, *, focus):
    """Copy the exact review and reference frame sheet for the same sampled demonstration."""
    from shutil import copyfile
    from buycode_transport import BUYCODE_MODEL

    doc = json.loads(path.read_text())
    expected = {"provider": "api.buycode.tech", "model": BUYCODE_MODEL, "effort": "high",
                "frame_indices": index["frame_indices"], "source_sha256": index["source_sha256"],
                "sheet_sha256": [s["sha256"] for s in index["sheets"]], "focus": focus}
    if any(doc.get(k) != v for k, v in expected.items()) or not doc.get("response_id"):
        raise ValueError("Existing study does not match this demonstration, model or review focus")
    ref = doc["reference_image"]
    if ref["file"] != "demonstration-reference.jpg" or digest(path.parent / ref["file"]) != ref["sha256"]:
        raise ValueError("Mismatched demonstration reference image")
    out.mkdir(exist_ok=False)
    copyfile(path.parent / ref["file"], out / ref["file"])
    return Path(copyfile(path, out / "buycode-study.json"))


def study(folder, key, out, *, focus=None):
    from buycode_transport import BUYCODE_MODEL, response, output_json
    index=json.loads((folder/"alignment.json").read_text())
    frames=index["frame_indices"]
    if (frames!=sorted(set(frames)) or frames[0]!=0 or frames[-1]!=index["available_frames"]-1
            or tuple(index["views"])!=VIEWS or frames!=[f for sheet in index["sheets"] for f in sheet["frames"]]):
        raise ValueError("Incomplete or unordered sampled demonstration")
    out.mkdir(exist_ok=False)
    content=[dict(type="input_text",text=json.dumps(dict(frame_indices=frames,cameras=VIEWS,
                        available_frames=index["available_frames"],fps=index["fps"],readings=index["readings"])))]
    for sheet in index["sheets"]:
        path=folder/sheet["image"]
        if digest(path)!=sheet["sha256"]:
            raise ValueError("Changed demonstration image "+path.name)
        content.append(dict(type="input_image",detail="high",
                       image_url="data:image/jpeg;base64,"+base64.b64encode(path.read_bytes()).decode("ascii")))
    instructions=STUDY + ("\n\n" + focus if focus else "")
    (out / "study-instructions.txt").write_text(instructions)
    for attempt in range(2):
        doc=response(key,dict(instructions=instructions,input=[dict(role="user",content=content)],max_output_tokens=6500),
                     out/"api_events.jsonl","sampled_demonstration")
        try:
            note=output_json(doc)
            if (isinstance(note,dict) and note.get("context_note") and isinstance(note.get("limits"),list)
                and all(note.get(field) and all(isinstance(row.get("frames"),list) and row["frames"]
                    and all(type(f) is int and f in frames for f in row["frames"]) for row in note[field])
                    for field in ("observations","rules"))):
                break
        except (AttributeError,KeyError,ValueError,TypeError):
            pass
        write(out/f"format-{attempt+1}.json",dict(response_id=doc.get("id"),
              messages=[item for item in doc["output"] if item.get("type")=="message"]))
        instructions+="\nUse exact original integer sample indices from frame_indices in all citations."
    else:
        raise ValueError("BuyCode returned no valid frame-referenced demonstration review")
    citations=sorted({f for o in note["observations"] for f in o["frames"]})
    chosen=[citations[round(i*(len(citations)-1)/7)] for i in range(8)] if len(citations)>8 else citations
    card=Image.new("RGB",(2*576,((len(chosen)+1)//2)*117),"#1b2228")
    for i,f in enumerate(chosen):
        sheet=next(s for s in index["sheets"] if f in s["frames"])
        y=234*sheet["frames"].index(f)
        with Image.open(folder/sheet["image"]) as im:
            card.paste(im.crop((0,y,1152,y+234)).resize((576,117),Image.Resampling.LANCZOS),((i%2)*576,(i//2)*117))
    image=out/"demonstration-reference.jpg"
    card.save(image,quality=92)
    path=out/"buycode-study.json"
    write(path,dict(provider="api.buycode.tech",model=BUYCODE_MODEL,served_model=doc.get("model"),effort="high",
        response_id=doc.get("id"),source_frames=len(frames),available_frames=index["available_frames"],frame_indices=frames,
        focus=focus,usage=doc.get("usage"),sample_interval_s=index["regular_stride"]/index["fps"],
        dense_windows_s=index.get("dense_windows_s",[]),
        reviewed_camera_frames=4*len(frames),views=VIEWS,source_sha256=index["source_sha256"],
        sheet_sha256=[s["sha256"] for s in index["sheets"]],reference_image=dict(file=image.name,sha256=digest(image),
        frames=chosen),study=note))
    print(f"BuyCode reviewed {len(frames)} synchronized samples from four views.",flush=True)
    return path


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--interval-s",type=float,default=4)
    parser.add_argument("--dense-window",type=float,nargs=2,action="append",default=[],metavar=("START_S","END_S"))
    args=parser.parse_args()
    prepare(args.source,args.output,interval_s=args.interval_s,dense_windows=args.dense_window)
