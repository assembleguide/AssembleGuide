"""D02 retry performance diagnostic, with current-frame inference.
Preview throttling, hand-only resizing, optional two-view parallel hand detection.
Original decision rules unchanged; parallel mode must be validated on target hardware.
All approvals are simulated and server verdicts remain pending. Uses the original
A/C/B modules and a conservative TOP reverse/residual change check. No automatic
rollback, no full-board verification, no live webcam validation.
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
import csv
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'src'))


class StableWindow:
    """Causal sampling after a judge request; no future frame lookup."""
    def __init__(self, start, index, count=5, spacing=.06, duration=.4, gap=.15):
        self.start = start
        self.last_t = start
        self.last_index = index-1
        self.count, self.spacing, self.duration, self.gap = count, spacing, duration, gap
        self.samples = []

    def feed(self, pair, safe, new_request=False):
        t, i = pair.time_s, pair.top.index
        if not safe:
            return 'hand_or_motion'
        if i != self.last_index+1 or t-self.last_t > self.gap or (new_request and self.samples):
            return 'gap_or_new_request'
        if t-self.start > self.duration+1e-9:
            return 'window_end'
        self.last_index, self.last_t = i, t
        if not self.samples or t-self.samples[-1].time_s >= self.spacing-1e-9:
            self.samples.append(pair)
        return 'sample_limit' if len(self.samples) == self.count else None


def retry_action(can_accept, no_change, guard_clear, interrupted):
    """Never promote a reference on an unresolved or interrupted observation."""
    if interrupted or not guard_clear:
        return 'hold_and_retry'
    if can_accept:
        return 'simulated_accept'
    if no_change:
        return 'keep_reference_no_change'
    return 'hold_and_retry'


def change_guard(ref_rect, cur_rect, observe):
    """Reuse A's directional detector; reverse flags possible accepted loss.
    Residual check flags a second disconnected addition. Neither proves integrity.
    The candidate mask is taken from the same rectified coordinate system.
    """
    if ref_rect is None or cur_rect is None or ref_rect.shape != cur_rect.shape:
        return 'board_unavailable'
    if observe(cur_rect, ref_rect) is not None:
        return 'reverse_change_review'
    primary = observe(ref_rect, cur_rect)
    if primary is None:
        return 'clear'
    if primary.region.touches_edge:
        return 'edge_review'
    mask = primary.region.mask.astype(bool)
    if mask.shape != cur_rect.shape[:2] or not mask.any():
        return 'mask_review'
    residual = cur_rect.copy()
    residual[mask] = ref_rect[mask]
    if observe(ref_rect, residual) is not None:
        return 'extra_change_review'
    return 'clear'


def self_test():
    from types import SimpleNamespace as N
    from check_realtime_verify import can_advance
    def pair(i): return N(time_s=i/30,top=N(index=i))
    w=StableWindow(1/30,1)
    ends=[w.feed(pair(i),True) for i in range(1,10)]
    assert ends[-1]=='sample_limit' and [p.top.index for p in w.samples]==[1,3,5,7,9]
    w=StableWindow(1/30,1); w.feed(pair(1),True)
    assert w.feed(pair(2),False)=='hand_or_motion'
    w=StableWindow(1/30,1); w.feed(pair(1),True)
    assert w.feed(pair(3),True)=='gap_or_new_request'
    w=StableWindow(1/30,1); w.feed(pair(1),True)
    assert w.feed(pair(2),True,True)=='gap_or_new_request'
    w=StableWindow(1/30,1,duration=.04); w.feed(pair(1),True); w.feed(pair(2),True)
    assert w.feed(pair(3),True)=='window_end'
    assert can_advance('CORRECT',3,5,3)
    assert not can_advance('UNKNOWN',5,5,5)
    assert not can_advance('CORRECT',2,5,2)
    assert not can_advance('CORRECT',3,5,2)
    # Retry sequence: accept first, reject next, retry same reference, then accept.
    accepted=0; ref=0
    for ok,nc,guard,intr,index,expected_state in [
        (True,False,True,False,10,(1,10)),
        (False,False,True,False,20,(1,10)),
        (True,False,False,False,30,(1,10)),
        (False,True,True,False,40,(1,10)),
        (True,False,True,True,50,(1,10)),
        (True,False,True,False,60,(2,60))]:
        if retry_action(ok,nc,guard,intr)=='simulated_accept': accepted+=1;ref=index
        assert (accepted,ref)==expected_state
    import numpy as np
    def fake_observe(ref,cur):
        mask=(cur>ref).any(axis=-1)
        if not mask.any():return None
        # test double emits first connected component (each active pixel separate here)
        coords=np.argwhere(mask);m=np.zeros_like(mask);m[tuple(coords[0])]=True
        return N(region=N(mask=m,touches_edge=False))
    empty=np.zeros((4,4,3),dtype=np.uint8);one=empty.copy();one[1,1]=100
    two=one.copy();two[3,3]=100
    assert change_guard(empty,one,fake_observe)=='clear'
    assert change_guard(one,empty,fake_observe)=='reverse_change_review'
    assert change_guard(empty,two,fake_observe)=='extra_change_review'
    assert change_guard(one,one,fake_observe)=='clear'
    assert change_guard(None,one,fake_observe)=='board_unavailable'
    print('SELF TEST OK: 20 checks (window, retry, reference retention, change guard)')


class StageTimes:
    def __init__(self):
        self.seconds=Counter(); self.calls=Counter()
    @contextmanager
    def measure(self, name):
        t=time.perf_counter()
        try: yield
        finally:
            self.seconds[name]+=time.perf_counter()-t; self.calls[name]+=1
    def report(self):
        return {k:{'seconds':v,'calls':self.calls[k], 'mean_ms':1000*v/self.calls[k]} for k,v in sorted(self.seconds.items(),key=lambda kv:-kv[1])}
    def call(self,name,func,*args,**kwargs):
        with self.measure(name):return func(*args,**kwargs)
    def iterate(self,source):
        it=iter(source)
        while True:
            try:
                with self.measure('video_decode_pair'): pair=next(it)
            except StopIteration: return
            yield pair


def hand_frame(frame, max_side):
    if not max_side:return frame
    import cv2
    h,w=frame.image.shape[:2]
    if max(h,w)<=max_side:return frame
    scale=max_side/max(h,w)
    return replace(frame,image=cv2.resize(frame.image,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA))


@contextmanager
def parallel_hand_detectors(factory, model):
    """TOP on calling thread, SIDE on a dedicated single worker.

    Create, invoke and close each MediaPipe tracker on its own thread.
    Wait for both views of a pair before advancing, so no frame reordering.
    Exceptions propagate; never replace a failed detection with no-hand.
    """
    with ExitStack() as top_stack, ThreadPoolExecutor(max_workers=1, thread_name_prefix='side-hand') as worker:
        top = factory(top_stack, model)
        side_stack = ExitStack()
        try:
            side = worker.submit(factory, side_stack, model).result()
            def detect(top_frame, side_frame):
                side_future = worker.submit(side.detect, side_frame)
                try:
                    tr = top.detect(top_frame)
                finally:
                    wait([side_future])
                return tr, side_future.result()
            yield detect
        finally:
            # Queued after any in-flight SIDE inference, even on interrupt.
            worker.submit(side_stack.close).result()


def parallel_self_test():
    import threading
    barrier = threading.Barrier(2, timeout=5)
    created, closed = [], []
    class Fake:
        def __init__(self, stack, model):
            self.owner = threading.get_ident()
            self.frames = []
            self.role = len(created)
            created.append(self)
            def close():
                assert threading.get_ident() == self.owner
                closed.append(self.role)
            stack.callback(close)
        def detect(self, frame):
            assert threading.get_ident() == self.owner
            self.frames.append(frame)
            barrier.wait()
            if frame == 'fail':
                raise RuntimeError('injected detector failure')
            return frame, self.role
    with parallel_hand_detectors(Fake, None) as detect:
        assert detect(1, 11) == ((1, 0), (11, 1))
        assert detect(2, 12) == ((2, 0), (12, 1))
        assert created[0].owner != created[1].owner
        try:
            detect(3, 'fail')
        except RuntimeError as exc:
            assert str(exc) == 'injected detector failure'
        else:
            raise AssertionError('SIDE error must propagate')
    assert created[0].frames == [1, 2, 3] and created[1].frames == [11, 12, 'fail']
    assert sorted(closed) == [0, 1]
    print('PARALLEL SELF TEST OK: overlap, thread ownership, ordering, error propagation, cleanup')


def should_render(snapshot,preview,n,stride):
    return snapshot or (preview and n%stride==0)


def compare_runs(old,new):
    keys=('request_id','step_before','step_after','reference_top_before','reference_top_after','samples','votes','verdict','errors','window_stop','guard_review','action','assembly_verdict')
    def rows(p):
        with (p/'step_verdicts.csv').open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    def load(p):return json.loads((p/'realtime_summary.json').read_text(encoding='utf-8-sig'))
    a,b=rows(old),rows(new); x,y=load(old),load(new)
    diffs=[]
    for i in range(max(len(a),len(b))):
        if i>=len(a) or i>=len(b):diffs.append({'row':i+1,'reason':'missing row'});continue
        d={k:[a[i].get(k),b[i].get(k)] for k in keys if a[i].get(k)!=b[i].get(k)}
        for k in ('request_time_s','decision_video_time_s'):
            av,bv=a[i].get(k),b[i].get(k)
            if av!=bv and (not av or not bv or abs(float(av)-float(bv))>1e-6):d[k]=[av,bv]
        if d:diffs.append({'row':i+1,'differences':d})
    summary_keys=('video_pair','processed_pairs','requests','simulated_accepted_steps','counts','side_offset_s','plate_surface_z_mm','initial_pair','calibration_status','assembly_verdict')
    sd={k:[x.get(k),y.get(k)] for k in summary_keys if x.get(k)!=y.get(k)}
    complete=all(z.get('stop_reason')=='eof' and z.get('error') is None for z in (x,y))
    fps0,fps1=x.get('processed_pairs_per_second'),y.get('processed_pairs_per_second')
    result=dict(completed_both=complete,decision_trace_equal=complete and not diffs and not sd,summary_differences=sd,decision_differences=diffs,baseline_fps=fps0,new_fps=fps1,speedup=fps1/fps0 if fps0 and fps1 else None, limitation='Same trace on this recording is not proof of general accuracy or live performance.')
    print(json.dumps(result,indent=2,ensure_ascii=False));return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--preview-stride',type=int,default=5,help='Render preview every N pairs; always render event snapshots')
    p.add_argument('--hand-max-side',type=int,default=0,help='Experimental hand detector resize only; 0 preserves original')
    p.add_argument('--parallel-hands',action='store_true',help='Experimental: TOP and SIDE on separate threads, no skipped frames')
    p.add_argument('--compare',nargs=2,type=Path,metavar=('BASELINE','NEW'))
    p.add_argument('--top',default=os.getenv('TOP'));p.add_argument('--side',default=os.getenv('SIDE'))
    p.add_argument('--side-offset',type=float,required=False,default=None)
    p.add_argument('--max-skew-ms',type=float,default=40.)
    p.add_argument('--top-roi',nargs=4,type=int,default=[347,206,746,1009],help='Provisional D02 motion ROI; verify on actual video')
    p.add_argument('--plate-surface-z-mm',type=float,default=None)
    p.add_argument('--calibration',type=Path,default=ROOT/'configs/calibration/d2.yaml')
    p.add_argument('--data-dir',type=Path,default=ROOT.parent/'AssembleGuide/data/d1')
    p.add_argument('--model',type=Path,default=Path.home()/'.cache/assembleguide/hand_landmarker.task')
    p.add_argument('--output',type=Path,default=ROOT/'runs/realtime/d02_diagnostic')
    p.add_argument('--inspect-start',type=Path,help='Save first paired images as one JPG and exit before model loading')
    p.add_argument('--confirm-empty-start',action='store_true',help='Manually verified first paired frame is empty')
    p.add_argument('--preview',action='store_true')
    p.add_argument('--ar-mode',choices=['2d','3d'],default='3d')
    p.add_argument('--upload',action='store_true')
    p.add_argument('--api',default=os.getenv('ASSEMBLEGUIDE_API','http://127.0.0.1:8001'))
    a=p.parse_args()
    if a.compare: compare_runs(*a.compare);return
    if a.self_test:
        self_test()
        from dataclasses import dataclass
        import numpy as np
        @dataclass
        class Dummy: image: object; index: int; time_s: float
        f=Dummy(np.zeros((192,108,3),np.uint8),3,.1)
        assert hand_frame(f,0) is f
        g=hand_frame(f,96);assert g.image.shape==(96,54,3) and g.index==3 and g.time_s==.1
        assert should_render(True,False,1,5) and should_render(False,True,5,5) and not should_render(False,True,4,5)
        t=StageTimes();assert list(t.iterate([1,2]))==[1,2] and t.calls['video_decode_pair']==3
        assert t.call('test',sum,[1,2])==3 and t.calls['test']==1
        print('PERFORMANCE SELF TEST OK: 5 additional checks');parallel_self_test();return
    if a.preview_stride<1 or a.hand_max_side<0:p.error('Invalid preview stride or hand max side')
    perf=StageTimes()
    if not a.top or not a.side or a.side_offset is None or not math.isfinite(a.side_offset):p.error('Both D02 paths and explicit --side-offset required')
    if not a.inspect_start and not a.confirm_empty_start:p.error('Inspect first paired frame, then use --confirm-empty-start')
    if not a.inspect_start and not a.model.is_file():p.error(f'Model missing: {a.model}')
    import cv2
    import numpy as np
    import yaml
    from check_top_recognition import CLASSES,read_image
    from check_d2_verify import orientation,snap
    from check_realtime_verify import can_advance
    from assembleguide.common.video_source import PairedFileSource
    from check_realtime_hand import HandDetector,Motion
    from realtime_hand import HandGate
    from assembleguide.board.pose import estimate_pose,rectify,RectifyGrid
    from assembleguide.change.block import observe_new_block
    from assembleguide.board.pose3d import CameraIntrinsics
    from assembleguide.layer.estimate import LayerConfig
    from assembleguide.geometry import observe_geometry,GeometryObservation,render_guidance
    from assembleguide.recog.recognizer import Recognizer
    from assembleguide.common.design import load_design,load_blocks,resolve,footprint,STUD_MM
    from assembleguide.verify.core import ExpectedStep,Observation,verify_frame,verify_majority,Verdict
    from check_d2_ar import save_frame
    from replay_d2_to_server import request
    top_path,side_path=Path(a.top).resolve(),Path(a.side).resolve()
    session=top_path.name.removesuffix('_TOP.mp4')
    if session not in ('D02_P1_01','D02_P1_02','D02_P2_02','D02_P3_04') or top_path.name!=session+'_TOP.mp4' or side_path.name!=session+'_SIDE.mp4':
        p.error('This diagnostic supports matching D02_P1_01, D02_P1_02, D02_P2_02 or D02_P3_04 pairs')
    if a.inspect_start:
        from preview_d2_frames import tile,save_jpg
        with PairedFileSource(top_path,side_path,a.side_offset,a.max_skew_ms) as source:
            first=next(iter(source),None)
            if first is None:raise RuntimeError('No paired frames')
            if first.time_s>=2.0:raise RuntimeError('First pair is too late for the known empty start')
            target=a.inspect_start.resolve();target.parent.mkdir(parents=True,exist_ok=True)
            image=np.hstack([tile(first.top.image,f'TOP {first.top.time_s:.3f}s f{first.top.index}'),tile(first.side.image,f'SIDE {first.side.time_s:.3f}s f{first.side.index}')])
            save_jpg(target,image)
            print('INSPECT EMPTY START:',target);return
    out=a.output.resolve(); data=a.data_dir.resolve(); calpath=a.calibration.resolve(); a.model=a.model.resolve()
    if out.exists():raise FileExistsError(f'Output exists: {out}; choose --output NEW_PATH')
    os.chdir(ROOT)
    cal=yaml.safe_load(calpath.read_text(encoding='utf-8-sig'));top,side=cal['top'],cal['side']
    if cal.get('status')!='provisional_d2_estimate':raise ValueError('Use the recording provisional D2 calibration only')
    x0,y0,x1,y1=a.top_roi;tw,th=top['resolution_wh']
    if not (0<=x0<x1<=tw and 0<=y0<y1<=th):raise ValueError('Invalid TOP motion ROI')
    z=a.plate_surface_z_mm if a.plate_surface_z_mm is not None else cal['plate_surface_z_mm']
    if z is None or not math.isfinite(z):p.error('Explicit provisional --plate-surface-z-mm 0 needed')
    camera=CameraIntrinsics(matrix=np.asarray(top['camera_matrix'],dtype=np.float64),dist_coeffs=np.asarray(top['dist_coeffs'],dtype=np.float64))
    layer_cfg=LayerConfig(base_y=float(side['base_y']),px_per_mm=float(side['px_per_mm']),block_height_mm=float(side['block_height_mm']),tolerance_mm=float(side['tolerance_mm']))
    roi=tuple(map(int,side['roi'])); wside,hside=side['resolution_wh']
    if not (0<=roi[0]<roi[2]<=wside and 0<=roi[1]<roi[3]<=hside):raise ValueError('Invalid side ROI')
    cfgpath=ROOT/'configs/default.yaml';cfg=yaml.safe_load(cfgpath.read_text(encoding='utf-8-sig'))
    board=cfg['board'];grid=RectifyGrid.from_config(board,board_path=board['config'])
    rcfg=cfg['recog']
    if rcfg['backbone']!='dinov2_vits14' or not rcfg['use_head'] or int(rcfg['shots'])!=5:raise ValueError('Expected final DINOv2 5-shot head')
    design=load_design(ROOT/'designs/D02.json');blocks=load_blocks(ROOT/'configs/blocks.yaml');w,h=design['plate']
    from assembleguide.common.design import check_design
    issues=check_design(design,blocks,(w,h))
    if issues:raise ValueError('Invalid design: '+ '; '.join(issues))
    model=Recognizer.from_config(str(cfgpath),device='cpu')
    for k in CLASSES:
        imgs=sorted((data/k).glob('*.jpg'))[:5]
        if len(imgs)!=5:raise ValueError(f'Missing D1 support: {k}')
        model.register(k,[read_image(x) for x in imgs])
    print('REGISTER OK | diagnostic similarity proxy, no area filter',flush=True)
    out.mkdir(parents=True,exist_ok=False)
    unknown=Observation(None,None,None,None,None,None,None)
    def observe(ref,cur):
        def rect(im):
            pose=estimate_pose(im,min_markers=board['min_markers'],pad_px=board['pad_px'],board_path=board['config'])
            return rectify(im,pose,grid) if pose.ok and not pose.stale else None
        with perf.measure('change_guard'):
            guard=change_guard(rect(ref.top.image),rect(cur.top.image),lambda r,c:observe_new_block(r,c,grid,cfg['change']))
        if guard!='clear':
            return unknown,dict(guard=guard,geometry_reason=guard,geometry_ok=False,height_mm=None,observed_block=None,similarity_score=None,x=None,y=None,layer=None,orientation=None)
        o=perf.call('geometry',observe_geometry,ref.top.image,cur.top.image,ref.side.image,cur.side.image,layer_cfg=layer_cfg,camera=camera,grid=grid,side_roi=roi,plate_surface_z_mm=z,max_reprojection_error_px=float(cal['max_reprojection_error_px']))
        height=getattr(o.layer_result,'height_mm',None)
        result=dict(guard=guard,geometry_reason=o.reason,geometry_ok=bool(o.ok),height_mm=height,observed_block=None,similarity_score=None,x=None,y=None,layer=None,orientation=None)
        if o.block is None:
            return (Observation(False,None,None,None,None,None,None) if o.reason=='no_new_block' else unknown),result
        if o.block.region.touches_edge:
            result['geometry_reason']='edge_touch_review';return unknown,result
        pred=perf.call('fewshot',model.predict,cv2.cvtColor(o.block.crop,cv2.COLOR_RGB2BGR))
        bid=pred.block_id if pred.block_id in blocks else None
        score=float(pred.score)
        if not math.isfinite(score) or not 0<=score<=1 or bid is None:score=None
        x=y=rot=layer=None
        if o.ok and o.center_mm is not None and bid is not None:
            layer=o.layer;rot,fr=orientation(getattr(o,'corrected_angle_deg',None),blocks[bid],15.)
            if fr is not None:
                sx,sy=footprint(blocks[bid],fr);x,y=snap(*o.center_mm,sx,sy,STUD_MM,.45)
                if x is not None and not (0<=x and 0<=y and x+sx<=w and y+sy<=h):x=y=None
        result.update(observed_block=bid,similarity_score=score,x=x,y=y,layer=layer,orientation=rot)
        return Observation(True,x,y,layer,bid,score,rot),result
    def expected(place):
        return ExpectedStep(place.step,place.block,place.x,place.y,place.layer,None if place.sx==place.sy else place.rot%180)
    def first_anchor(obs):
        s=design['steps'][0];square=blocks[s['block']]['w']==blocks[s['block']]['h']
        votes=Counter((o.stud_x,o.stud_y) for o in obs if o.change_detected is True and o.brick_id==s['block'] and o.layer==s.get('layer',1) and o.confidence is not None and o.confidence>=.6 and o.stud_x is not None and o.stud_y is not None and (square or o.orientation==s.get('rot',0)%180))
        if not votes:return None
        (x,y),n=votes.most_common(1)[0]
        if n<3 or n/len(obs)<.6:return None
        plan=resolve(design,blocks,start=(x,y))
        if any(not(0<=q.x and 0<=q.y and q.x+q.sx<=w and q.y+q.sy<=h) for q in plan):return None
        return plan
    frame_fields=['request_id','step','reference_top_index','top_index','side_index','time_s','guard','geometry_reason','geometry_ok','height_mm','observed_block','similarity_score','x','y','layer','orientation','frame_verdict']
    verdict_fields=['request_id','step_before','step_after','reference_top_before','reference_top_after','request_time_s','decision_video_time_s','samples','votes','verdict','errors','window_stop','guard_review','action','assembly_verdict']
    accepted=0;plan=None;default_plan=resolve(design,blocks);halted=False;review_reason='';results=[];ref=None;initial_pair=None
    pending=None;rid=0;n=0;last='START';stop='eof';source=None;last_pair=None
    gate=HandGate(.41,5,.15);mt=Motion(tuple(a.top_roi),tuple(top['resolution_wh']));ms=Motion(roi,tuple(side['resolution_wh']))
    sid=None;records=[];readback=False;error=None;start=time.perf_counter()
    base=a.api.rstrip('/')
    def save_receipt():
        (out/'api_receipt.json').write_text(json.dumps(dict(session_id=sid,records=records,readback_ok=readback,assembly_verdict='pending'),indent=2,allow_nan=False),encoding='utf-8')
    def upload(result,details,pairs,support):
        if not a.upload:return
        k=support[-1] if result['action']=='simulated_accept' else len(details)-1
        d=details[k] if k>=0 else {}
        # No mm coordinates: the observed x/y are stud indices.
        e=dict(session_id=sid,method='final',step=result['step_before'],t=result['decision_video_time_s'],state='judge',hand_present=False,pred_block=d.get('observed_block'),pred_score=d.get('similarity_score'),pred_x_mm=None,pred_y_mm=None,pred_rot=d.get('orientation') if d.get('geometry_ok') else None,pred_layer=d.get('layer') if d.get('geometry_ok') else None,verdict='pending',error_type=None,latency_s=None)
        response=request(base,f'/sessions/{sid}/steps',e)
        if response['session_id']!=sid:raise RuntimeError('API session mismatch')
        records.append(dict(event_id=response['event_id'],event=e,diagnostic_verdict=result['verdict'],request_id=result['request_id']));save_receipt()
    def finish(win,why,decision_pair,fw,vw,ff,vf):
        nonlocal accepted,plan,ref,halted,last,review_reason
        before=accepted+1;ref_before=ref.top.index;obs=[];details=[];pairs=win.samples
        for pair in pairs:
            o,d=observe(ref,pair);obs.append(o);details.append(d)
        proposal=plan if plan is not None else first_anchor(obs)
        e=expected((proposal or default_plan)[accepted])
        per=perf.call('verify_frame',lambda:[verify_frame(e,o,min_confidence=.6) for o in obs])
        all_no_change=bool(obs) and all(o.change_detected is False for o in obs)
        v=perf.call('verify_majority',verify_majority,e,obs,min_confidence=.6,min_agreeing_frames=3,min_agreement_fraction=.6) if obs else Verdict('UNKNOWN',total_frames=0)
        if not all_no_change and proposal is None:v=Verdict('UNKNOWN',total_frames=len(obs),details='No stable first anchor')
        if v.status=='NO_CHANGE' and not all_no_change:v=Verdict('UNKNOWN',total_frames=len(obs),details='Mixed change evidence')
        interrupted=why in ('hand_or_motion','gap_or_new_request','eof_in_window','user_interrupt')
        if interrupted:v=Verdict('UNKNOWN',total_frames=len(obs),details='Interrupted stable window')
        support=[i for i,d in enumerate(per) if d.status=='CORRECT']
        guards=sorted({d['guard'] for d in details if d['guard']!='clear'})
        if guards:v=Verdict('UNKNOWN',total_frames=len(obs),details=';'.join(guards))
        action=retry_action(proposal is not None and can_advance(v.status,v.winning_votes,len(obs),len(support)),v.status=='NO_CHANGE' and all_no_change,not guards,interrupted)
        if action=='simulated_accept':
            ref=pairs[support[-1]];plan=proposal;accepted+=1;halted=False;review_reason=''
        elif action=='keep_reference_no_change':
            halted=False;review_reason=''
        else:
            halted=True;review_reason=';'.join(guards) or v.status
        for pair,d,ver in zip(pairs,details,per):
            fw.writerow(dict(request_id=rid,step=before,reference_top_index=ref_before,top_index=pair.top.index,side_index=pair.side.index,time_s=pair.time_s,frame_verdict=ver.status,**d))
        ff.flush()
        result=dict(request_id=rid,step_before=before,step_after=accepted+1 if accepted<len(design['steps']) else 'complete',reference_top_before=ref_before,reference_top_after=ref.top.index,request_time_s=win.start,decision_video_time_s=decision_pair.time_s,samples=len(obs),votes=v.winning_votes,verdict=v.status,errors=';'.join(v.errors),window_stop=why,guard_review=';'.join(guards),action=action,assembly_verdict='pending')
        vw.writerow(result);vf.flush();results.append(result);last=v.status
        print(f'REQ {rid} STEP {before}: {last} | {v.winning_votes}/{len(obs)} | {action} | ref {ref_before}->{ref.top.index}',flush=True)
        # An interrupted window is not a confirmed hand-free event; keep local only.
        if not interrupted:upload(result,details,pairs,support)
    def render(pair,state,snapshot=False):
        active=(plan or default_plan); target=active[accepted] if accepted<len(active) else None
        pose=estimate_pose(pair.top.image);tracked=bool(pose.ok and not pose.stale)
        obs=GeometryObservation(pose=pose,reason='pending')
        image=render_guidance(pair.top.image,obs,target if tracked else None,len(active),status='pending',camera=camera if a.ar_mode=='3d' else None,block_height_mm=float(side['block_height_mm']),plate_surface_z_mm=z,max_reprojection_error_px=float(cal['max_reprojection_error_px']))
        banner=np.zeros((130,image.shape[1],3),np.uint8)
        lines=[f'D02 ONE-PASS SIMULATION | accepted {accepted}/{len(active)} | frame {pair.top.index}',f'Target: {target.block if target else "NONE"} | {state} | last {last}',f'{("RESTORE ACCEPTED BOARD" if "reverse_change" in review_reason else "HOLD / RETRY") if halted else "DIAGNOSTIC"} | PENDING | ref {ref.top.index}']
        for j,line in enumerate(lines):cv2.putText(banner,line,(15,32+j*38),cv2.FONT_HERSHEY_SIMPLEX,.72,(80,215,255) if halted else (255,255,255),2,cv2.LINE_AA)
        display=np.vstack((banner,image))
        if snapshot:save_frame(out/f'ar_{pair.top.index:04d}.jpg',display)
        if a.preview:
            cv2.imshow('AssembleGuide D02 one-pass simulation',cv2.resize(display,(0,0),fx=.4,fy=.4))
            return cv2.waitKey(1)&255 in (ord('q'),27)
        return False
    try:
        with ExitStack() as stack:
            source=stack.enter_context(PairedFileSource(top_path,side_path,a.side_offset,a.max_skew_ms))
            if a.parallel_hands:
                detect_parallel=stack.enter_context(parallel_hand_detectors(HandDetector,a.model))
            else:
                td=HandDetector(stack,a.model);sd=HandDetector(stack,a.model)
            ff=stack.enter_context((out/'frame_votes.csv').open('w',encoding='utf-8',newline=''));fw=csv.DictWriter(ff,fieldnames=frame_fields);fw.writeheader()
            vf=stack.enter_context((out/'step_verdicts.csv').open('w',encoding='utf-8',newline=''));vw=csv.DictWriter(vf,fieldnames=verdict_fields);vw.writeheader()
            hf=stack.enter_context((out/'hand_states.csv').open('w',encoding='utf-8',newline=''));hw=csv.writer(hf);hw.writerow(['top_index','side_index','time_s','side_time_s','skew_ms','top_hand_count','side_hand_count','top_motion_ratio','side_motion_ratio','gate_state','request'])
            if a.upload:
                if request(base,'/health').get('status')!='ok':raise RuntimeError('API health check failed')
                sid=request(base,'/sessions',{'design_id':'D02','participant':'RETRY_'+session,'mode':'ar'})['session_id'];save_receipt()
            print('HAND DETECTORS READY | one pass, no saved logs',flush=True)
            for pair in perf.iterate(source):
                n+=1;last_pair=pair
                if pair.top.image.shape[1::-1]!=tuple(top['resolution_wh']) or pair.side.image.shape[1::-1]!=tuple(side['resolution_wh']):raise ValueError('Calibration resolution mismatch')
                if a.parallel_hands:
                    # Measure joint wall time once; avoid double-counting overlap.
                    with perf.measure('hand_pair_parallel'):
                        (th,_),(sh,_)=detect_parallel(hand_frame(pair.top,a.hand_max_side),hand_frame(pair.side,a.hand_max_side))
                else:
                    with perf.measure('hand_top'):
                        th,_=td.detect(hand_frame(pair.top,a.hand_max_side))
                    with perf.measure('hand_side'):
                        sh,_=sd.detect(hand_frame(pair.side,a.hand_max_side))
                with perf.measure('motion'):
                    tm,sm=mt.update(pair.top.image),ms.update(pair.side.image)
                hand=bool(th or sh);motion=tm is None or sm is None or max(tm,sm)>=.006
                r=gate.update(pair.time_s,hand,motion);snapshot=False
                hw.writerow([pair.top.index,pair.side.index,pair.time_s,pair.side.time_s,pair.skew_ms,th,sh,tm,sm,r.state,int(r.request)])
                if ref is None:
                    pose=estimate_pose(pair.top.image)
                    if pair.time_s>=2.0 or hand or not pose.ok or pose.stale:raise RuntimeError('Initial empty reference not usable')
                    ref=pair;initial_pair=dict(top_index=pair.top.index,side_index=pair.side.index,top_time_s=pair.top.time_s,side_time_s=pair.side.time_s);snapshot=True
                if pending is not None:
                    why=pending.feed(pair,not(hand or motion),r.request)
                    if why is not None:
                        finish(pending,why,pair,fw,vw,ff,vf);pending=None;snapshot=True
                if r.request:
                    rid+=1
                    if accepted==len(design['steps']):
                        result=dict(request_id=rid,step_before=accepted+1,step_after=accepted+1 if accepted<len(design['steps']) else 'complete',reference_top_before=ref.top.index,reference_top_after=ref.top.index,request_time_s=pair.time_s,decision_video_time_s=None,samples=0,votes=0,verdict='COMPLETE_REPLAY',errors='',window_stop='',guard_review='',action='not_evaluated',assembly_verdict='pending')
                        vw.writerow(result);vf.flush();results.append(result);print(f'REQ {rid}: {result["verdict"]}',flush=True)
                    elif pending is None:
                        pending=StableWindow(pair.time_s,pair.top.index);pending.feed(pair,not(hand or motion))
                if n%100==0:print(f'PAIR {n}: {r.state} | simulated accepted {accepted}',flush=True)
                if should_render(snapshot,a.preview,n,a.preview_stride):
                    if perf.call('ar_render_preview',render,pair,r.state,snapshot):stop='user_interrupt';break
                elif a.preview:
                    if cv2.waitKey(1)&255 in (ord('q'),27):stop='user_interrupt';break
            if pending is not None and last_pair is not None:
                # An incomplete final window cannot advance, even if some votes agree.
                finish(pending,'eof_in_window' if stop=='eof' else 'user_interrupt',last_pair,fw,vw,ff,vf)
            if not n:raise RuntimeError('No paired frames processed')
            if a.upload:
                saved=request(base,f'/sessions/{sid}/steps')
                readback=len(saved)==len(records) and all(row['event_id']==rec['event_id'] and all(row.get(k)==v for k,v in rec['event'].items()) for row,rec in zip(saved,records))
                save_receipt()
                if not readback:raise RuntimeError('API readback mismatch')
    except KeyboardInterrupt:
        stop='user_interrupt'
    except Exception as exc:
        stop='error';error=f'{type(exc).__name__}: {exc}';raise
    finally:
        if a.preview:cv2.destroyAllWindows()
        elapsed=time.perf_counter()-start
        summary=dict(mode='one_pass_retry_file_simulation',video_pair=session,initial_pair=initial_pair,stop_reason=stop,error=error,processed_pairs=n,requests=rid,simulated_accepted_steps=accepted,total_steps=len(design['steps']),counts=dict(Counter(r['verdict'] for r in results)),held_on_unaccepted_change=halted,retry_holds=sum(r['action']=='hold_and_retry' for r in results),guard_reviews=sum(bool(r.get('guard_review')) for r in results),side_offset_s=a.side_offset,plate_surface_z_mm=z,calibration_status=cal.get('status'),physical_sync_verified=False,assembly_verdict='pending',elapsed_wall_s=elapsed,processed_pairs_per_second=n/elapsed if elapsed else None,api_session_id=sid,api_events=len(records),api_readback_ok=readback,pair_stats=asdict(source.stats) if source else None,limitations=['D02 diagnostic only; first paired board visually confirmed empty','provisional calibration and offset; similarity proxy; no area filter','one-pass causal frame sampling, not live webcam timing','retry at next hand-gate request; no actual approval or automatic rollback; reverse/residual change guard is conservative and not a full-board proof; completion stops additional checks','API final is a compatibility label; all verdicts pending','synchronous processing may be too slow for live capture'])
        summary['performance_settings']=dict(preview=a.preview,preview_stride=a.preview_stride,hand_max_side=a.hand_max_side,parallel_hands=a.parallel_hands)
        if a.parallel_hands:summary['limitations'].append('parallel hand mode is experimental; compare decision trace and validate on target hardware')
        timing=perf.report()
        measured=sum(x['seconds'] for x in timing.values())
        (out/'performance.json').write_text(json.dumps(dict(elapsed_wall_s=elapsed,processed_pairs=n,processed_pairs_per_second=summary['processed_pairs_per_second'],stages=timing,unattributed_seconds=max(0,elapsed-measured),settings=summary['performance_settings']),indent=2,allow_nan=False),encoding='utf-8')
        (out/'realtime_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
        print(json.dumps(summary,indent=2));print('SAVED:',out)

if __name__=='__main__':main()
