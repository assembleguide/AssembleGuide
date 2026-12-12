"""AssembleGuide live-camera prototype. Preserves HD UI and model/Verify logic.
Camera preview works without calibration; assembly requires measured calibration.
D01/D02 design selection, D02 experimental. Host timestamps are not hardware sync.
All approvals remain diagnostic/pending until live validation. No video selection.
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


class LiveWindow(StableWindow):
    def __init__(self,start,index):
        super().__init__(start,index,count=5,spacing=.06,duration=1.2,gap=.35)
    def feed(self,pair,safe,new_request=False):
        t,i=pair.time_s,pair.top.index
        if not safe:return 'hand_or_motion'
        if i<=self.last_index or t<self.last_t or t-self.last_t>self.gap or (new_request and self.samples):return 'gap_or_new_request'
        if t-self.start>self.duration+1e-9:return 'window_end'
        self.last_index,self.last_t=i,t
        if not self.samples or t-self.samples[-1].time_s>=self.spacing-1e-9:self.samples.append(pair)
        return 'sample_limit' if len(self.samples)==self.count else None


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



WINDOW = 'AssembleGuide | Live Camera'
VIEW_W, VIEW_H = 1280, 800
TOP_BOX = (32, 118, 544, 382)
DEFAULT_VIEW_SIZE = (1600, 1000)
BUTTONS = {'pause':(400,737,550,782), 'restart':(565,737,715,782),
           'stop':(730,737,880,782), 'blink':(1080,737,1256,782)}


def dpi_aware():
    """Avoid Windows bitmap scaling; must run before creating any windows."""
    if sys.platform!='win32':return
    try:
        import ctypes
        if ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):return
    except (AttributeError,OSError):pass
    try:
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()
    except (AttributeError,OSError):pass


def view_size_for(width,height):
    scale=min(width/VIEW_W,height/VIEW_H,2.)
    # Keep the original 8:5 aspect ratio with integer pixel dimensions.
    units=max(1,round(scale*160))
    return 8*units,5*units


class DisplayCV:
    """Draw UI primitives at native display resolution, in logical coordinates."""
    def __init__(self,canvas):
        import cv2
        self.cv=cv2;self.s=canvas.shape[1]/VIEW_W
    def __getattr__(self,name):return getattr(self.cv,name)
    def pt(self,p):return tuple(round(v*self.s) for v in p)
    def thick(self,t):return max(1,round(t*self.s)) if t>0 else t
    def rectangle(self,im,p,q,c,t=1,*a,**kw):return self.cv.rectangle(im,self.pt(p),self.pt(q),c,self.thick(t),*a,**kw)
    def circle(self,im,p,r,c,t=1,*a,**kw):return self.cv.circle(im,self.pt(p),max(1,round(r*self.s)),c,self.thick(t),*a,**kw)
    def line(self,im,p,q,c,t=1,*a,**kw):return self.cv.line(im,self.pt(p),self.pt(q),c,self.thick(t),*a,**kw)
    def arrowedLine(self,im,p,q,c,t=1,*a,**kw):return self.cv.arrowedLine(im,self.pt(p),self.pt(q),c,self.thick(t),*a,**kw)
    def ellipse(self,im,p,axes,angle,start,end,c,t=1,*a,**kw):return self.cv.ellipse(im,self.pt(p),self.pt(axes),angle,start,end,c,self.thick(t),*a,**kw)
    def fillConvexPoly(self,im,pts,c,*a,**kw):
        import numpy as np
        return self.cv.fillConvexPoly(im,np.rint(pts*self.s).astype(np.int32),c,*a,**kw)
    def putText(self,im,text,p,font,sz,c,t=1,*a,**kw):
        return self.cv.putText(im,text,self.pt(p),font,sz*self.s,c,self.thick(t),*a,**kw)
    def getTextSize(self,text,font,sz,t):
        (w,h),base=self.cv.getTextSize(text,font,sz*self.s,self.thick(t))
        return (round(w/self.s),round(h/self.s)),round(base/self.s)


def rounded_rect(canvas, x, y, w, h, color, radius=10):
    cv2=DisplayCV(canvas)
    r=max(0,min(radius,w//2,h//2))
    cv2.rectangle(canvas,(x+r,y),(x+w-r,y+h),color,-1)
    cv2.rectangle(canvas,(x,y+r),(x+w,y+h-r),color,-1)
    for cx,cy in ((x+r,y+r),(x+w-r,y+r),(x+r,y+h-r),(x+w-r,y+h-r)):
        cv2.circle(canvas,(cx,cy),r,color,-1,cv2.LINE_AA)


def fit_rect(shape, box):
    h,w=shape[:2];x,y,bw,bh=box
    scale=min(bw/w,bh/h);nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
    return x+(bw-nw)//2,y+(bh-nh)//2,nw,nh


def warning_kind(held, verdict, tracked, target):
    if not (held and tracked and target is not None):return None
    if verdict.startswith('WRONG_') or verdict=='MULTIPLE_ERRORS':return 'wrong'
    return 'review'


def warning_polygon(frame, pose, target, camera, height, z, max_error, stud_mm=16.):
    """UI-only projection, following geometry.render_guidance's 3D/2D fallback."""
    import cv2
    import numpy as np
    if target is None or not pose.ok or pose.stale:return None,None
    pose3d=None; poly=None
    if camera is not None:
        from assembleguide.board.pose3d import estimate_pose3d
        from assembleguide.ar.overlay3d import placement_polygon_3d
        pose3d=estimate_pose3d(frame,camera)
        err=pose3d.reprojection_error_px
        if pose3d.ok and err is not None and np.isfinite(err) and err<=max_error:
            try:
                poly=placement_polygon_3d(target,pose3d,camera,block_height_mm=height,plate_surface_z_mm=z)
            except ValueError:pass
    if poly is None:
        x,y,sx,sy=target.x,target.y,target.sx,target.sy
        mm=np.float32([[x,y],[x+sx,y],[x+sx,y+sy],[x,y+sy]])*stud_mm
        try:poly=cv2.perspectiveTransform(mm.reshape(1,-1,2),np.linalg.inv(pose.H))[0]
        except (ValueError,np.linalg.LinAlgError,cv2.error):return None,pose3d
    poly=np.asarray(poly,dtype=float).reshape(-1,2)
    if len(poly)<3 or not np.isfinite(poly).all():return None,pose3d
    return poly,pose3d


def warning_color(kind, seconds, blink=True):
    if kind=='wrong':return (38,45,255) if not blink or int(seconds*2)%2==0 else (24,29,148)
    if kind=='review':return (42,170,255)
    return None


class TargetStrokeCV:
    """Isolated cv2 facade for the existing A overlay. Change only the color
    argument of a matching target outline, never thickness, points or line type.
    No global cv2 monkey patch; other threads / inference are unaffected.
    """
    def __init__(self,polygon,color):
        import cv2
        import numpy as np
        self.cv=cv2;self.poly=np.asarray(polygon,dtype=float).reshape(-1,2)
        self.color=color;self.hits=0
    def __getattr__(self,name):return getattr(self.cv,name)
    def matches(self,points):
        import numpy as np
        p=np.asarray(points,dtype=float).reshape(-1,2);q=self.poly
        if len(p)==len(q)+1 and np.linalg.norm(p[0]-p[-1])<=2.:p=p[:-1]
        if len(p)!=len(q):return False
        # Tolerate integer truncation and reversed / cyclic vertex ordering.
        for v in (q,q[::-1]):
            for shift in range(len(q)):
                if np.max(np.abs(p-np.roll(v,shift,axis=0)))<=2.5:return True
        return False
    def edge_matches(self,p1,p2):
        import numpy as np
        p=np.asarray([p1,p2],dtype=float);q=self.poly
        return any(np.max(np.abs(p-v))<=2.5 or np.max(np.abs(p-v[::-1]))<=2.5
                   for v in (np.asarray([q[i],q[(i+1)%len(q)]]) for i in range(len(q))))
    def polylines(self,img,pts,isClosed,color,thickness=1,lineType=8,shift=0):
        import numpy as np
        if isClosed and thickness>0:
            # Each original contour keeps its original coordinates, width and AA.
            contours=list(pts) if not (isinstance(pts,np.ndarray) and pts.ndim==2) else [pts]
            matched=[self.matches(np.asarray(p,dtype=float)/(1<<shift)) for p in contours]
            if any(matched):
                for p,hit in zip(contours,matched):
                    self.hits+=int(hit)
                    self.cv.polylines(img,[p],isClosed,self.color if hit else color,thickness,lineType,shift)
                return img
        return self.cv.polylines(img,pts,isClosed,color,thickness,lineType,shift)
    def line(self,img,pt1,pt2,color,thickness=1,lineType=8,shift=0):
        import numpy as np
        if thickness>0 and self.edge_matches(np.asarray(pt1)/(1<<shift),np.asarray(pt2)/(1<<shift)):
            color=self.color;self.hits+=1
        return self.cv.line(img,pt1,pt2,color,thickness,lineType,shift)
    def rectangle(self,img,pt1,pt2,color,thickness=1,lineType=8,shift=0):
        import numpy as np
        x,y=pt1;u,v=pt2
        if thickness>0 and self.matches(np.asarray([[x,y],[u,y],[u,v],[x,v]])/(1<<shift)):
            color=self.color;self.hits+=1
        return self.cv.rectangle(img,pt1,pt2,color,thickness,lineType,shift)


def clone_with_cv(draw,proxy):
    """Copy the overlay's function globals, including same-module helpers.
    The installed overlay.py itself is never modified.
    """
    import cv2
    from types import FunctionType
    env=dict(draw.__globals__)
    for key,value in tuple(env.items()):
        if value is cv2:env[key]=proxy
        elif any(value is getattr(cv2,n) for n in ('polylines','line','rectangle')):
            name=next(n for n in ('polylines','line','rectangle') if value is getattr(cv2,n));env[key]=getattr(proxy,name)
    for key,value in tuple(env.items()):
        if isinstance(value,FunctionType) and value.__globals__ is draw.__globals__:
            fn=FunctionType(value.__code__,env,value.__name__,value.__defaults__,value.__closure__)
            fn.__kwdefaults__=value.__kwdefaults__;env[key]=fn
    fn=FunctionType(draw.__code__,env,draw.__name__,draw.__defaults__,draw.__closure__)
    fn.__kwdefaults__=draw.__kwdefaults__
    return fn


def render_warning_variant(renderer,frame,obs,target,total,kwargs,polygon,color):
    """Run A's original renderer with its original stroke, changing color only.
    Fail closed to normal guidance if the installed overlay is not compatible.
    """
    from types import FunctionType
    draw=renderer.__globals__.get('draw')
    if not isinstance(draw,FunctionType) or polygon is None:return None
    proxy=TargetStrokeCV(polygon,color)
    env=dict(renderer.__globals__);env['draw']=clone_with_cv(draw,proxy)
    fn=FunctionType(renderer.__code__,env,renderer.__name__,renderer.__defaults__,renderer.__closure__)
    fn.__kwdefaults__=renderer.__kwdefaults__
    result=fn(frame,obs,target,total,**kwargs)
    return result if proxy.hits else None


def top_display_height(image,raw_shape,pose):
    """Display-only trim of unused lower background; retain board and margin.
    If geometry or renderer shape is uncertain, preserve the complete image.
    """
    import cv2
    import numpy as np
    rh,rw=raw_shape[:2];oh,ow=image.shape[:2]
    if not pose.ok or pose.stale or ow!=rw or oh<rh:return oh
    try:
        mm=np.float32([[[0,0],[192,0],[192,96],[0,96]]])
        corners=cv2.perspectiveTransform(mm,np.linalg.inv(pose.H))[0]
        if not np.isfinite(corners).all() or corners[:,1].min()<0 or corners[:,1].max()>=rh:return oh
        end=max(round(.70*rh),round(corners[:,1].max()+.20*rh))+(oh-rh)
        return end if end<.90*oh else oh
    except (ValueError,np.linalg.LinAlgError,cv2.error):return oh


def draw_controls(canvas, paused=False, blink=True, final=False):
    cv2=DisplayCV(canvas)
    display=canvas.copy()
    names={'pause':'Resume' if paused else 'Pause', 'restart':'Restart',
           'stop':'Close' if final else 'Stop','blink':'Flash: ON [B]' if blink else 'Flash: OFF [B]'}
    for key,(x,y,x2,y2) in BUTTONS.items():
        color=(71,58,45) if key!='blink' else (57,48,38)
        fg=(240,237,232) if not (key=='pause' and final) else (130,126,120)
        rounded_rect(display,x,y,x2-x,y2-y,color,8)
        text=names[key];sz=.60 if key!='blink' else .50
        tw=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,sz,1)[0][0]
        if key!='blink':
            tx=x+(x2-x-tw-25)//2;cx=tx+8;cy=y+22
            if key=='pause':
                cv2.circle(display,(cx,cy),9,fg,1,cv2.LINE_AA)
                if paused:cv2.fillConvexPoly(display,__import__('numpy').array([[cx-3,cy-5],[cx+5,cy],[cx-3,cy+5]],dtype='int32'),fg,cv2.LINE_AA)
                else:
                    for dx in (-2,2):cv2.line(display,(cx+dx,cy-4),(cx+dx,cy+4),fg,2,cv2.LINE_AA)
            elif key=='restart':
                cv2.ellipse(display,(cx,cy),(8,8),0,-70,235,fg,1,cv2.LINE_AA)
                cv2.line(display,(cx-5,cy-7),(cx-9,cy-8),fg,1,cv2.LINE_AA)
                cv2.line(display,(cx-9,cy-8),(cx-8,cy-2),fg,1,cv2.LINE_AA)
            else:cv2.rectangle(display,(cx-6,cy-6),(cx+6,cy+6),fg,1,cv2.LINE_AA)
            tx+=25
        else:tx=x+(x2-x-tw)//2
        cv2.putText(display,text,(tx,y+29),cv2.FONT_HERSHEY_SIMPLEX,sz,fg,1,cv2.LINE_AA)
    if paused:
        cv2.putText(display,'PAUSED - do not move blocks',(42,715),cv2.FONT_HERSHEY_SIMPLEX,.46,(65,180,255),1,cv2.LINE_AA)
    return display


def build_user_view(top_image, side_image, *, accepted, total, target, anchored,
                    state, verdict, held, review, tracked, time_s, final=False,
                    plan=(), fps=None, view_size=(VIEW_W,VIEW_H), design_id='D01', plate=(12,6)):
    """Display only; never mutates inference frames or decisions."""
    import numpy as np
    vw,vh=view_size
    canvas=np.full((vh,vw,3),(40,30,23),np.uint8)
    cv2=DisplayCV(canvas)
    white=(247,242,238); muted=(194,181,164); blue=(246,193,85)
    green=(140,211,105); amber=(65,180,255); red=(96,96,255)
    panel_color=(66,52,41);inset=(53,43,33)
    brick_colors={'R':(55,65,224),'B':(224,120,48),'Y':(32,207,245),'G':(82,165,65)}
    def label(text,x,y,size=.60,color=white,thick=1):
        cv2.putText(canvas,str(text),(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,thick,cv2.LINE_AA)
    def panel(x,y,w,h):rounded_rect(canvas,x,y,w,h,panel_color,12)
    def fit(im,box):
        x,y,w,h=fit_rect(im.shape,tuple(round(v*cv2.s) for v in box))
        interpolation=cv2.INTER_AREA if w<=im.shape[1] and h<=im.shape[0] else cv2.INTER_CUBIC
        canvas[y:y+h,x:x+w]=cv2.resize(im,(w,h),interpolation=interpolation)
    def brick(p,x,y,w,h,rotated=False):
        sx,sy=int(p.sx),int(p.sy)
        if rotated:sx,sy=sy,sx
        cell=min(w/max(sx,1),h/max(sy,1));bw,bh=round(sx*cell),round(sy*cell)
        x+=int((w-bw)/2);y+=int((h-bh)/2)
        col=brick_colors.get(p.block[0],muted)
        cv2.rectangle(canvas,(x,y),(x+bw,y+bh),col,-1)
        for j in range(sy):
            for i in range(sx):
                pos=(round(x+(i+.5)*cell),round(y+(j+.5)*cell));rad=max(2,round(cell*.30))
                cv2.circle(canvas,pos,rad,tuple(min(255,k+32) for k in col),-1,cv2.LINE_AA)
                cv2.circle(canvas,pos,rad,tuple(max(0,k-45) for k in col),1,cv2.LINE_AA)
    label('AssembleGuide',24,41,1.04,white,2)
    label(f'{design_id}  /  LIVE CAMERA  /  TEST',480,38,.64,amber)
    label(f'{fps:.2f} pairs/s' if fps is not None else '-- pairs/s',1082,38,.58,muted)
    panel(24,65,560,443);panel(600,65,656,284);panel(600,361,656,147)
    label('01  TOP / AR GUIDE',40,96,.69,white,2)
    label('Board tracked' if tracked else 'Board not tracked - guide hidden',40,117,.48,green if tracked else amber)
    fit(top_image,TOP_BOX)
    label('02  SIDE / HEIGHT VIEW',616,96,.69,white,2)
    fit(side_image,(616,108,624,229))
    label('03  REQUIRED BLOCK',616,386,.58,white,2)
    label('04  TARGET ASSEMBLY',1000,386,.52,white,2)
    if target is not None:
        brick(target,620,399,104,92)
        label(f'STEP {min(accepted+1,total)} / {target.block}',738,429,.77,blue,2)
        label(f'Grid ({target.x}, {target.y})  L{target.layer}  {target.rot} deg' if anchored else 'Suggested first position',738,455,.48,muted)
        label('Place one block at a time',738,480,.48,muted)
    else:label('All steps matched',622,451,.75,green,2)
    # D01 target schematic, matching TOP camera orientation.
    pw,ph=plate;gx,gy,cell=1120,396,min(8,94/max(pw,ph))
    cv2.rectangle(canvas,(gx,gy),(round(gx+ph*cell),round(gy+pw*cell)),(67,116,46),-1)
    for p in sorted(plan,key=lambda q:q.layer):
        x0=round(gx+p.y*cell);y0=round(gy+(pw-p.x-p.sx)*cell)
        x1=round(x0+p.sy*cell);y1=round(y0+p.sx*cell)
        col=brick_colors.get(p.block[0],muted)
        cv2.rectangle(canvas,(x0,y0),(x1-1,y1-1),col,-1)
        cv2.rectangle(canvas,(x0,y0),(x1-1,y1-1),(23,24,25),1)
    label('Top view (upper layers visible)',1002,489,.37,muted)
    # Full-width progress cards: completed / current / waiting.
    panel(24,520,1232,106)
    label('Assembly progress',42,549,.68,white,2)
    count=f'{accepted} / {total}'
    tw=cv2.getTextSize(count,cv2.FONT_HERSHEY_SIMPLEX,.73,2)[0][0]
    label(count,1237-tw,549,.73,white,2)
    width=1196/max(1,total)
    for i in range(total):
        x=42+round(i*width);end=42+round((i+1)*width)-7
        col=(64,87,37) if i<accepted else (145,86,49) if i==accepted else (81,69,57)
        rounded_rect(canvas,x,561,end-x,52,col,7)
        cx=(x+end)//2;cy=575
        fg=(176,225,155) if i<accepted else (242,235,224)
        if i<=accepted:
            cv2.circle(canvas,(cx,cy),8,fg,1,cv2.LINE_AA)
            if i<accepted:
                cv2.line(canvas,(cx-4,cy),(cx-1,cy+3),fg,2,cv2.LINE_AA)
                cv2.line(canvas,(cx-1,cy+3),(cx+4,cy-4),fg,2,cv2.LINE_AA)
            else:
                cv2.arrowedLine(canvas,(cx-4,cy),(cx+4,cy),fg,1,cv2.LINE_AA,tipLength=.45)
        else:cv2.circle(canvas,(cx,cy),7,fg,-1,cv2.LINE_AA)
        tag=plan[i].block if i<len(plan) else str(i+1)
        tw=cv2.getTextSize(tag,cv2.FONT_HERSHEY_SIMPLEX,.50,1)[0][0]
        label(tag,cx-tw//2,602,.50,white)
    kind=warning_kind(held,verdict,tracked,target)
    if final:
        heading='ALL STEPS MATCHED' if state=='COMPLETE' else 'SESSION STOPPED'
        hint='Diagnostic completion; full board not independently verified.' if accepted==total else 'Unresolved steps remain. Review diagnostic logs.'
        tint=green if state=='COMPLETE' and accepted==total else amber
    elif held:
        heading=verdict.replace('_',' ') if kind=='wrong' else 'REVIEW / RETRY'
        hint=('Restore last accepted board.' if 'reverse_change' in review else
              'Remove extra changes; retry one block.' if 'extra_change' in review else
              (f'Move the { {"B":"blue","R":"red","Y":"yellow"}.get(target.block[0],"required") } block to the highlighted target.' if target is not None else 'Move block to the highlighted target.') if verdict=='WRONG_POSITION' else
              'Use the required block.' if verdict=='WRONG_BLOCK' else
              'Check the required layer.' if verdict=='WRONG_LAYER' else
              'Rotate block to the guided angle.' if verdict=='WRONG_ORIENTATION' else
              'Check block, position and height; retry.')
        tint=red if kind=='wrong' else amber
    elif not tracked:heading='BOARD NOT TRACKED';hint='Keep board markers visible.';tint=amber
    elif target is None:heading='SIMULATED COMPLETION';hint='Full board not independently verified.';tint=green
    elif state.upper()=='HAND_IN':heading='HAND DETECTED';hint='Move hands away after placing the block.';tint=blue
    elif state.upper()=='SETTLING':heading='STABILIZING';hint='Keep the board still.';tint=blue
    elif state.upper()=='JUDGING':heading='CHECKING BLOCK';hint='Keep hands and blocks still until the result.';tint=blue
    elif verdict=='CORRECT':heading='PREVIOUS STEP ACCEPTED';hint='Place the next block and move hands away.';tint=green
    else:heading='FOLLOW THE GUIDE';hint='Place one block, then move hands away.';tint=blue
    # Full-width status card, visually separate from controls.
    alert_bg=(44,39,65) if held and kind=='wrong' and not final else (44,54,63) if tint==amber else (54,62,40) if tint==green else inset
    rounded_rect(canvas,24,638,1232,82,alert_bg,10)
    cv2.circle(canvas,(48,659),9,tint,1,cv2.LINE_AA)
    label('!' if tint in (red,amber) else 'i',45,664,.48,tint,1)
    label(heading,66,664,.70,tint,2)
    label(hint,42,690,.57,white)
    label(f'Last: {verdict}  |  Gate: {state.upper()}',42,709,.40,muted)
    label(f'Live {time_s:.2f}s',24,755,.48,muted)
    label('Result: PENDING',24,775,.43,muted)
    return canvas


class PreviewControls:
    """OpenCV UI only. Pause never feeds extra frames into the AI pipeline."""
    def __init__(self):
        self.paused=False;self.blink=True;self.restart=False;self.stop=False;self.pause_epoch=0
        self.canvas=None;self.alternate=None;self.kind=None;self.final=False;self.signature=None;self.builder=None
        self.warning_start=time.monotonic()
    def open(self):
        import cv2
        cv2.namedWindow(WINDOW,cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        size=DEFAULT_VIEW_SIZE
        if sys.platform=='win32':
            try:
                import ctypes
                u=ctypes.windll.user32;size=view_size_for(u.GetSystemMetrics(0)*.95,u.GetSystemMetrics(1)*.86)
            except (AttributeError,OSError):pass
        cv2.resizeWindow(WINDOW,*size);cv2.moveWindow(WINDOW,20,20)
        cv2.setMouseCallback(WINDOW,self.mouse)
    def mouse(self,event,x,y,flags,param):
        import cv2
        if event!=cv2.EVENT_LBUTTONUP or self.canvas is None:return
        x=x*VIEW_W/self.canvas.shape[1];y=y*VIEW_H/self.canvas.shape[0]
        for key,(x0,y0,x1,y1) in BUTTONS.items():
            if x0<=x<=x1 and y0<=y<=y1:self.action(key);break
    def action(self,key):
        if key=='pause' and not self.final:self.paused=not self.paused;self.pause_epoch+=1
        elif key=='restart':self.restart=True;self.stop=True
        elif key=='stop':self.stop=True
        elif key=='blink':self.blink=not self.blink
    def native_size(self):
        import cv2
        try:
            _,_,w,h=cv2.getWindowImageRect(WINDOW)
            if w>=320 and h>=200:return view_size_for(w,h)
        except (AttributeError,cv2.error):pass
        return DEFAULT_VIEW_SIZE
    def update(self,canvas,alternate,kind,final=False,builder=None):
        if kind!=self.kind:self.warning_start=time.monotonic()
        self.canvas,self.alternate,self.kind,self.final=canvas,alternate,kind,final
        self.builder=builder
        if final:self.paused=False
        self.signature=None
    def display(self,force=False):
        import cv2
        if self.canvas is None:return
        if self.builder is not None and (self.paused or self.final):
            size=self.native_size()
            if size!=self.canvas.shape[1::-1]:
                self.canvas,self.alternate=self.builder(size);self.signature=None
        elapsed=time.monotonic()-self.warning_start
        # Blink stays static when paused/final, and can be disabled with B.
        animate=self.blink and not self.paused and not self.final
        phase=int(elapsed*2)%2 if animate and self.kind=='wrong' else 0
        sig=(phase,self.paused,self.blink,self.final)
        if force or self.signature!=sig:
            canvas=self.alternate if phase and self.alternate is not None else self.canvas
            cv2.imshow(WINDOW,draw_controls(canvas,self.paused,self.blink,self.final))
            self.signature=sig
    def poll(self):
        import cv2
        if self.canvas is None:return self.stop
        while not self.stop:
            self.display()
            key=cv2.waitKey(50 if self.paused or self.final else 1)&255
            if key in (ord('q'),ord('Q'),27):self.action('stop')
            elif key==32:self.action('pause')
            elif key in (ord('r'),ord('R')):self.action('restart')
            elif key in (ord('b'),ord('B')):self.action('blink')
            try:
                if cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE)<1:self.stop=True
            except cv2.error:self.stop=True
            if not (self.paused or self.final):break
        return self.stop


def ui_self_test():
    import numpy as np
    from types import SimpleNamespace as N
    top=np.zeros((192,108,3),np.uint8);side=np.zeros((108,192,3),np.uint8)
    target=N(block='B2x2',x=5,y=1,sx=2,sy=2,layer=1,rot=0)
    args=dict(accepted=1,total=5,target=target,anchored=True,state='idle',verdict='CORRECT',held=False,review='',tracked=True,time_s=4.,plan=[target])
    good=build_user_view(top,side,**args)
    assert good.shape==(VIEW_H,VIEW_W,3) and good.dtype==np.uint8
    bad=build_user_view(top,side,**dict(args,held=True,verdict='WRONG_POSITION'))
    assert not np.array_equal(good,bad)
    assert not np.array_equal(good,build_user_view(top,side,**dict(args,final=True,state='EOF',accepted=5,target=None)))
    assert not top.any() and not side.any()
    assert warning_kind(True,'WRONG_POSITION',True,target)=='wrong'
    assert warning_kind(True,'MULTIPLE_ERRORS',True,target)=='wrong'
    assert warning_kind(True,'UNKNOWN',True,target)=='review'
    assert warning_kind(False,'CORRECT',True,target) is None
    assert warning_kind(True,'WRONG_POSITION',False,target) is None
    assert warning_kind(True,'WRONG_POSITION',True,None) is None
    assert warning_color('wrong',0)!=warning_color('wrong',.51)
    assert warning_color('wrong',0,False)==warning_color('wrong',.51,False)
    assert warning_color('review',0)==warning_color('review',.51)
    poly,_=warning_polygon(top,N(ok=True,stale=False,H=np.eye(3)),target,None,19.2,0,2)
    assert np.allclose(poly,[[80,16],[112,16],[112,48],[80,48]])
    assert warning_polygon(top,N(ok=False,stale=False),target,None,19.2,0,2)==(None,None)
    # Same source outline, different color arguments; no extra border pixels.
    import cv2
    q=np.int32([[20,20],[75,20],[75,75],[20,75]])
    original=np.zeros((100,100,3),np.uint8);bright=original.copy();dim=original.copy()
    cv2.polylines(original,[q],True,(255,255,0),2,cv2.LINE_8)
    for im,color in ((bright,warning_color('wrong',0)),(dim,warning_color('wrong',.51))):
        proxy=TargetStrokeCV(q,color);proxy.polylines(im,[q],True,(255,255,0),2,cv2.LINE_8)
        assert proxy.hits==1
        assert np.array_equal(im.any(axis=2),original.any(axis=2))
    assert not np.array_equal(bright,dim)
    assert not np.array_equal(bright,original)
    proxy=TargetStrokeCV(q,warning_color('wrong',0));other=np.zeros_like(original)
    proxy.polylines(other,[q+10],True,(255,255,0),2,cv2.LINE_8);assert proxy.hits==0
    assert view_size_for(1600,1000)==(1600,1000)
    hd=build_user_view(top,side,**args,view_size=(1600,1000));assert hd.shape==(1000,1600,3)
    assert draw_controls(hd).shape==hd.shape
    # Test actual native-resolution mouse coordinate mapping.
    ctrl=PreviewControls();ctrl.canvas=hd;ctrl.mouse(cv2.EVENT_LBUTTONUP,round(475*1.25),round(760*1.25),0,None);assert ctrl.paused
    # Test projection failure preserves full video.
    assert top_display_height(top,top.shape,N(ok=False,stale=False))==top.shape[0]
    assert not np.array_equal(draw_controls(good,False),draw_controls(good,True))
    c=PreviewControls();c.action('pause');assert c.paused;c.action('pause');assert not c.paused
    c.action('blink');assert not c.blink;c.action('restart');assert c.stop and c.restart
    assert BUTTONS['pause'][0]+BUTTONS['stop'][2]==VIEW_W
    assert all(y>=730 and y2<VIEW_H for x,y,x2,y2 in BUTTONS.values())
    assert TOP_BOX[1]+TOP_BOX[3]<520
    assert not np.array_equal(good[638:720],bad[638:720])
    print('HD UI SELF TEST OK: original-stroke color only, native layout, resize and controls')


def live_commit_clear(source,reference,top_roi,side_roi):
    """Conservative freshness check after expensive inference; no extra AI calls.
    Reject if the current two-view ROI differs or there is no fresh pair.
    Does not prove that no motion occurred in between.
    """
    from live_camera import choose_pair
    from assembleguide.hand.gate import Motion
    with source.cv:
        if source.error:return False
        now=time.monotonic()-source.origin
        pair=choose_pair(list(source.buffers[0]),list(source.buffers[1]),now,source.skew,source.age)
    if pair is None:return False
    for old,new,roi in ((reference.top,pair[0],top_roi),(reference.side,pair[1],side_roi)):
        if new.time_s<=old.time_s:return False
        motion=Motion(roi,old.image.shape[1::-1]);motion.update(old.image)
        ratio=motion.update(new.image)
        if ratio is None or ratio>=.006:return False
    return True


def live_window_test():
    from types import SimpleNamespace as N
    def f(i,t):return N(top=N(index=i),time_s=t)
    w=LiveWindow(.1,0)
    for i in range(4):assert w.feed(f(i*4,.1+i*.15),True) is None
    assert w.feed(f(16,.7),True)=='sample_limit'
    w=LiveWindow(.1,0);w.feed(f(0,.1),True)
    assert w.feed(f(10,.6),True)=='gap_or_new_request'
    print('LIVE WINDOW SELF TEST OK: dropped indices permitted, time gaps rejected')


def launch_gui():
    from live_camera_setup import launch
    return launch(ROOT)


def main():
    dpi_aware()
    if len(sys.argv)==1:
        args=launch_gui()
        if not args:return
        sys.argv.extend(args)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--ui-self-test',action='store_true',help='Test only the display composition without AI dependencies')
    p.add_argument('--preview-stride',type=int,default=5,help='Render preview every N pairs; always render event snapshots')
    p.add_argument('--hand-max-side',type=int,default=720,help='Hand detector resize only; 0 preserves original')
    p.add_argument('--parallel-hands',action='store_true',help='Experimental: TOP and SIDE on separate threads, no skipped frames')
    p.add_argument('--top-index',type=int,default=0);p.add_argument('--side-index',type=int,default=1)
    p.add_argument('--design',choices=['D01','D02'],default='D01')
    p.add_argument('--camera-check',action='store_true',help='Preview live cameras without AI or calibration')
    p.add_argument('--top-rotation',type=int,choices=[0,90,180,270],default=0);p.add_argument('--side-rotation',type=int,choices=[0,90,180,270],default=0)
    p.add_argument('--max-skew-ms',type=float,default=40.)
    p.add_argument('--calibration',type=Path,default=ROOT/'configs/calibration/live.yaml')
    p.add_argument('--data-dir',type=Path,default=ROOT.parent/'AssembleGuide/data/d1')
    p.add_argument('--model',type=Path,default=Path.home()/'.cache/assembleguide/hand_landmarker.task')
    p.add_argument('--output',type=Path,default=None)
    p.add_argument('--preview',action='store_true',default=True)
    p.add_argument('--ar-mode',choices=['2d','3d'],default='3d')
    p.add_argument('--upload',action='store_true',help='Upload pending events after capture, not during judging')
    p.add_argument('--participant',default='DEV_TEST')
    p.add_argument('--api',default=os.getenv('ASSEMBLEGUIDE_API','http://127.0.0.1:8001'))
    a=p.parse_args()
    if a.ui_self_test:ui_self_test();return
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
        print('PERFORMANCE SELF TEST OK: 5 additional checks');parallel_self_test();ui_self_test()
        from live_camera import self_test as camera_test
        camera_test();live_window_test();from experiment_log import self_test as trial_test
        trial_test();return
    if a.preview_stride<1 or a.hand_max_side<0:p.error('Invalid preview stride or hand max side')
    perf=StageTimes()
    from live_camera import LatestCameraSource,load_live_calibration
    if a.top_index==a.side_index or min(a.top_index,a.side_index)<0:p.error('Select distinct cameras')
    if a.camera_check:
        from live_camera_setup import camera_preview
        camera_preview(a.top_index,a.side_index,a.top_rotation,a.side_rotation,a.max_skew_ms);return
    try:cal=load_live_calibration(a.calibration,a.top_index,a.side_index)
    except Exception as exc:p.error(f'Live calibration required: {exc}')
    if not a.model.is_file():p.error(f'Model missing: {a.model}')
    a.parallel_hands=True
    from datetime import datetime
    if a.output is None:a.output=ROOT/'runs/live'/f'{a.design}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    import cv2
    import numpy as np
    import yaml
    from check_top_recognition import CLASSES,read_image
    from check_d2_verify import orientation,snap
    from check_realtime_verify import can_advance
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
    from experiment_log import TrialLog,participant_id,write_json,show_result
    from experiment_api import upload_pending
    session=participant_id(a.participant)
    out=a.output.resolve();data=a.data_dir.resolve();a.model=a.model.resolve()
    if not data.is_dir() and (ROOT/'data/d1').is_dir():data=ROOT/'data/d1'
    if out.exists():raise FileExistsError(f'Output exists: {out}; choose --output NEW_PATH')
    os.chdir(ROOT);top,side=cal['top'],cal['side'];z=cal['plate_surface_z_mm']
    camera=CameraIntrinsics(matrix=np.asarray(top['camera_matrix'],dtype=np.float64),dist_coeffs=np.asarray(top['dist_coeffs'],dtype=np.float64))
    layer_cfg=LayerConfig(base_y=float(side['base_y']),px_per_mm=float(side['px_per_mm']),block_height_mm=float(side['block_height_mm']),tolerance_mm=float(side['tolerance_mm']))
    roi=tuple(map(int,side['roi'])); wside,hside=side['resolution_wh']
    if not (0<=roi[0]<roi[2]<=wside and 0<=roi[1]<roi[3]<=hside):raise ValueError('Invalid side ROI')
    cfgpath=ROOT/'configs/default.yaml';cfg=yaml.safe_load(cfgpath.read_text(encoding='utf-8-sig'))
    board=cfg['board'];grid=RectifyGrid.from_config(board,board_path=board['config'])
    rcfg=cfg['recog']
    if rcfg['backbone']!='dinov2_vits14' or not rcfg['use_head'] or int(rcfg['shots'])!=5:raise ValueError('Expected final DINOv2 5-shot head')
    design=load_design(ROOT/'designs'/f'{a.design}.json');blocks=load_blocks(ROOT/'configs/blocks.yaml');w,h=design['plate']
    from assembleguide.common.design import check_design
    issues=check_design(design,blocks,(w,h))
    if issues:raise ValueError('Invalid assembly design: '+ '; '.join(issues))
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
    pending=None;rid=0;n=0;last='START';stop='stopped';source=None;last_pair=None
    gate=HandGate(.60,5,.35);mt=Motion(tuple(top['motion_roi']),tuple(top['resolution_wh']));ms=Motion(roi,tuple(side['resolution_wh']))
    last_pause_epoch=0
    sid=None;records=[];readback=False;error=None;start=time.perf_counter()
    trial=TrialLog(out,a.design,session,len(design['steps']))
    spool=[];api_error=None
    def save_spool():
        write_json(out/'api_pending.json',dict(design_id=a.design,participant_id=session,records=spool))
    save_spool()
    base=a.api.rstrip('/')
    def upload(result,details,pairs,support):
        k=support[-1] if result['action']=='simulated_accept' else len(details)-1
        d=details[k] if k>=0 else {}
        e=dict(method='final',step=result['step_before'],t=result['decision_video_time_s'],state='judge',hand_present=False,pred_block=d.get('observed_block'),pred_score=d.get('similarity_score'),pred_x_mm=None,pred_y_mm=None,pred_rot=d.get('orientation') if d.get('geometry_ok') else None,pred_layer=d.get('layer') if d.get('geometry_ok') else None,verdict='pending',error_type=None,latency_s=None)
        spool.append(dict(event=e,diagnostic_verdict=result['verdict'],request_id=result['request_id']));save_spool()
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
        interrupted=why in ('hand_or_motion','gap_or_new_request','eof_in_window','user_interrupt','paused','live_board_changed','camera_failure')
        if interrupted:v=Verdict('UNKNOWN',total_frames=len(obs),details='Interrupted stable window')
        support=[i for i,d in enumerate(per) if d.status=='CORRECT']
        guards=sorted({d['guard'] for d in details if d['guard']!='clear'})
        if guards:v=Verdict('UNKNOWN',total_frames=len(obs),details=';'.join(guards))
        action=retry_action(proposal is not None and can_advance(v.status,v.winning_votes,len(obs),len(support)),v.status=='NO_CHANGE' and all_no_change,not guards,interrupted)
        if action=='simulated_accept' and not live_commit_clear(source,pairs[support[-1]],tuple(top['motion_roi']),roi):
            why='live_board_changed';interrupted=True;action='hold_and_retry';v=Verdict('UNKNOWN',total_frames=len(obs),details='Live board changed or fresh pair unavailable during check');guards.append('live_board_changed')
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
        trial.decision(result,accepted)
        print(f'REQ {rid} STEP {before}: {last} | {v.winning_votes}/{len(obs)} | {action} | ref {ref_before}->{ref.top.index}',flush=True)
        # An interrupted window is not a confirmed hand-free event; keep local only.
        if not interrupted:upload(result,details,pairs,support)
    controls=PreviewControls()
    def render(pair,state,snapshot=False,final=False):
        active=(plan or default_plan); target=active[accepted] if accepted<len(active) else None
        pose=estimate_pose(pair.top.image);tracked=bool(pose.ok and not pose.stale)
        kind=warning_kind(halted,last,tracked,target)
        cam=camera if a.ar_mode=='3d' else None
        height=float(side['block_height_mm']);max_err=float(cal['max_reprojection_error_px'])
        poly,pose3d=warning_polygon(pair.top.image,pose,target,cam,height,z,max_err,STUD_MM) if kind else (None,None)
        obs=GeometryObservation(pose=pose,pose3d=pose3d,reason='pending')
        kwargs=dict(status='pending',camera=cam,block_height_mm=height,plate_surface_z_mm=z,max_reprojection_error_px=max_err)
        shown_target=target if tracked else None
        alt=None;image=None
        if kind and poly is not None:
            try:
                image=render_warning_variant(render_guidance,pair.top.image,obs,shown_target,len(active),kwargs,poly,warning_color(kind,0))
                if image is not None and kind=='wrong':
                    alt=render_warning_variant(render_guidance,pair.top.image,obs,shown_target,len(active),kwargs,poly,warning_color(kind,.51))
                if image is None or (kind=='wrong' and alt is None):
                    image=alt=None
                    if not getattr(controls,'warned_stroke',False):
                        print('UI: original AR stroke could not be matched; keeping original guide and error card.',flush=True);controls.warned_stroke=True
            except (TypeError,ValueError,AttributeError,cv2.error) as exc:
                image=alt=None
                if not getattr(controls,'warned_stroke',False):
                    print('UI: original AR stroke recolor unavailable:',exc,flush=True);controls.warned_stroke=True
        if image is None:image=render_guidance(pair.top.image,obs,shown_target,len(active),**kwargs)
        end=top_display_height(image,pair.top.image.shape,pose)
        image=image[:end];alt=alt[:end] if alt is not None and alt.shape[1:]==image.shape[1:] and alt.shape[0]>=end else None
        fps=n/max(time.perf_counter()-start,1e-6)
        view_args=dict(accepted=accepted,total=len(active),target=target,anchored=plan is not None,state=state,verdict=last,held=halted,review=review_reason,tracked=tracked,time_s=pair.time_s,final=final,plan=active,fps=fps,design_id=a.design,plate=(w,h))
        def compose(size):
            normal=build_user_view(image,pair.side.image,**view_args,view_size=size)
            dim=None
            if alt is not None:
                # Only replace the TOP video panel; all UI elements are identical.
                import cv2
                dim=normal.copy();scale=size[0]/VIEW_W
                x,y,w,h=fit_rect(alt.shape,tuple(round(v*scale) for v in TOP_BOX))
                interpolation=cv2.INTER_AREA if w<=alt.shape[1] and h<=alt.shape[0] else cv2.INTER_CUBIC
                dim[y:y+h,x:x+w]=cv2.resize(alt,(w,h),interpolation=interpolation)
            return normal,dim
        display,dim=compose(controls.native_size() if a.preview else DEFAULT_VIEW_SIZE)
        if snapshot:save_frame(out/f'ar_{pair.top.index:04d}.jpg',draw_controls(display))
        if a.preview:
            controls.update(display,dim,kind,final,builder=compose)
            return controls.poll()
        return False
    try:
        with ExitStack() as stack:
            source=stack.enter_context(LatestCameraSource(a.top_index,a.side_index,top_rotation=top['rotation_deg'],side_rotation=side['rotation_deg'],top_wh=top['resolution_wh'],side_wh=side['resolution_wh'],max_skew_ms=a.max_skew_ms))
            if a.parallel_hands:
                detect_parallel=stack.enter_context(parallel_hand_detectors(HandDetector,a.model))
            else:
                td=HandDetector(stack,a.model);sd=HandDetector(stack,a.model)
            ff=stack.enter_context((out/'frame_votes.csv').open('w',encoding='utf-8',newline=''));fw=csv.DictWriter(ff,fieldnames=frame_fields);fw.writeheader()
            vf=stack.enter_context((out/'step_verdicts.csv').open('w',encoding='utf-8',newline=''));vw=csv.DictWriter(vf,fieldnames=verdict_fields);vw.writeheader()
            hf=stack.enter_context((out/'hand_states.csv').open('w',encoding='utf-8',newline=''));hw=csv.writer(hf);hw.writerow(['top_index','side_index','time_s','side_time_s','skew_ms','top_hand_count','side_hand_count','top_motion_ratio','side_motion_ratio','gate_state','request'])
            if a.preview:controls.open()
            print('LIVE HAND DETECTORS READY | keep empty board still; wait for confirmation',flush=True)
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
                snapshot=False
                if controls.pause_epoch!=last_pause_epoch:
                    last_pause_epoch=controls.pause_epoch
                    if trial.start is not None:trial.paused=True
                    if pending is not None and ref is not None:finish(pending,'paused',pair,fw,vw,ff,vf);pending=None;snapshot=True
                    gate=HandGate(.60,5,.35)
                r=gate.update(pair.time_s,hand,motion)
                hw.writerow([pair.top.index,pair.side.index,pair.time_s,pair.side.time_s,pair.skew_ms,th,sh,tm,sm,r.state,int(r.request)])
                if ref is None:
                    pose=estimate_pose(pair.top.image)
                    if hand or not pose.ok or pose.stale:
                        if render(pair,'HAND_IN' if hand else 'IDLE'):stop='user_interrupt';break
                        continue
                    from live_camera_setup import confirm_empty
                    if not confirm_empty(pair):stop='user_interrupt';break
                    # Refuse a stale or visibly changed empty board after confirmation.
                    if not live_commit_clear(source,pair,tuple(top['motion_roi']),roi):
                        print('Board moved or no fresh pair; confirm the empty board again.',flush=True);continue
                    # Exact displayed empty pair is the reference; rearm on future hand events.
                    gate=HandGate(.60,5,.35)
                    ref=pair;initial_pair=dict(top_index=pair.top.index,side_index=pair.side.index,top_time_s=pair.top.time_s,side_time_s=pair.side.time_s);snapshot=True
                    trial.begin()
                if pending is not None:
                    why=pending.feed(pair,not(hand or motion),r.request)
                    if why is not None:
                        finish(pending,why,pair,fw,vw,ff,vf);pending=None;snapshot=True
                if r.request:
                    rid+=1;trial.request(rid)
                    if accepted==len(design['steps']):
                        result=dict(request_id=rid,step_before=accepted+1,step_after=accepted+1 if accepted<len(design['steps']) else 'complete',reference_top_before=ref.top.index,reference_top_after=ref.top.index,request_time_s=pair.time_s,decision_video_time_s=None,samples=0,votes=0,verdict='COMPLETE_REPLAY',errors='',window_stop='',guard_review='',action='not_evaluated',assembly_verdict='pending')
                        vw.writerow(result);vf.flush();results.append(result);print(f'REQ {rid}: {result["verdict"]}',flush=True)
                    elif pending is None:
                        pending=LiveWindow(pair.time_s,pair.top.index);pending.feed(pair,not(hand or motion))
                if accepted==len(design['steps']):
                    stop='complete';trial.end=trial.clock();break
                if n%100==0:print(f'PAIR {n}: {r.state} | simulated accepted {accepted}',flush=True)
                if should_render(snapshot,a.preview,n,a.preview_stride):
                    if perf.call('ar_render_preview',render,pair,'JUDGING' if pending is not None else r.state,snapshot):stop='user_interrupt';break
                elif a.preview:
                    if controls.poll():stop='user_interrupt';break
            if pending is not None and last_pair is not None:
                # An incomplete final window cannot advance, even if some votes agree.
                finish(pending,'user_interrupt',last_pair,fw,vw,ff,vf)
            if not n:raise RuntimeError('No paired frames processed')
    except KeyboardInterrupt:
        stop='user_interrupt'
    except Exception as exc:
        stop='error';error=f'{type(exc).__name__}: {exc}';raise
    finally:
        elapsed=time.perf_counter()-start
        trial.paused=trial.paused or controls.pause_epoch!=last_pause_epoch
        report=trial.finish(stop,accepted)
        # Release cameras before network I/O. Always preserve local data, including failed runs.
        if a.upload and spool:
            try:
                receipt=upload_pending(out,base);sid=receipt['session_id'];records=receipt['records'];readback=receipt['readback_ok']
            except Exception as exc:
                api_error=str(exc);print('API upload failed; local logs preserved:',api_error,flush=True)
        summary=dict(mode='live_camera_diagnostic',design_id=a.design,camera_indices=[a.top_index,a.side_index],initial_pair=initial_pair,stop_reason=stop,error=error,processed_pairs=n,requests=rid,simulated_accepted_steps=accepted,total_steps=len(design['steps']),counts=dict(Counter(r['verdict'] for r in results)),held_on_unaccepted_change=halted,retry_holds=sum(r['action']=='hold_and_retry' for r in results),guard_reviews=sum(bool(r.get('guard_review')) for r in results),side_offset_s=0.0,plate_surface_z_mm=z,calibration_status=cal.get('status'),physical_sync_verified=False,assembly_verdict='pending',elapsed_wall_s=elapsed,processed_pairs_per_second=n/elapsed if elapsed else None,api_session_id=sid,api_events=len(records),api_readback_ok=readback,pair_stats=asdict(source.stats) if source else None,limitations=['Live prototype; D02 and hardware not validated','Host read timestamps are not sensor exposure timestamps; driver buffers may add delay','Latest-frame capture drops old frames; short hand movements may be missed','Live gate .60s, gap .35s, sample window 1.2s are experimental; keep board still until verdict','Similarity proxy; no area filter; no full-board proof or automatic rollback','All approvals diagnostic; API verdict pending; final board not independently verified','Precommit fresh ROI comparison is conservative, not proof of no intervening hand motion'])
        summary['api_error']=api_error
        summary['experiment_result']='experiment_result.json'
        summary['ui_mode']='dual_view_live_hd'
        summary['live_gate_settings']=dict(quiet_s=.60,quiet_frames=5,max_gap_s=.35,window_s=1.2,samples=5)
        summary['ar_recolor_unavailable']=bool(getattr(controls,'warned_stroke',False))
        summary['ui_restart_requested']=controls.restart
        summary['limitations'].append('UI pause and display overhead are included in wall time; FPS is not a controlled benchmark.')
        summary['performance_settings']=dict(preview=a.preview,preview_stride=a.preview_stride,hand_max_side=a.hand_max_side,parallel_hands=a.parallel_hands)
        if a.parallel_hands:summary['limitations'].append('parallel hand mode is experimental; compare decision trace and validate on target hardware')
        timing=perf.report()
        measured=sum(x['seconds'] for x in timing.values())
        (out/'performance.json').write_text(json.dumps(dict(elapsed_wall_s=elapsed,processed_pairs=n,processed_pairs_per_second=summary['processed_pairs_per_second'],stages=timing,unattributed_seconds=max(0,elapsed-measured),settings=summary['performance_settings']),indent=2,allow_nan=False),encoding='utf-8')
        (out/'realtime_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
        print(json.dumps(summary,indent=2));print('SAVED:',out)
        if a.preview:
            try:
                if stop=='complete' and error is None and last_pair is not None and ref is not None:
                    print('Diagnostic steps matched. Result saved.',flush=True)
            except Exception as exc:
                print('UI close warning:',exc,flush=True)
            finally:cv2.destroyAllWindows()
            if trial.start is not None and not controls.restart:
                try:show_result(report,out)
                except Exception as exc:print('Result UI unavailable; JSON saved:',exc,flush=True)

    if controls.restart and error is None:
        from datetime import datetime
        args=[];skip=False
        for item in sys.argv[1:]:
            if skip:skip=False;continue
            if item=='--output':skip=True;continue
            if item.startswith('--output='):continue
            args.append(item)
        fresh=out.with_name(out.name+'_restart_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        sys.argv=[sys.argv[0],*args,'--output',str(fresh)]
        return True
    return False

if __name__=='__main__':
    while main():pass
