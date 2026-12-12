"""Bounded dual-camera input. Host arrival timestamps, NOT exposure sync."""
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Thread, Condition, Event
import math
import time
import cv2
from assembleguide.common.video_source import Frame, FramePair

@dataclass
class LiveStats:
    top_read: int = 0
    side_read: int = 0
    paired: int = 0
    top_unpaired: int = 0
    side_unpaired: int = 0
    rejected_live: int = 0
    max_host_skew_ms: float = 0.
    max_pair_age_ms: float = 0.


def rotate(im, degrees):
    return cv2.rotate(im, {90:cv2.ROTATE_90_CLOCKWISE,180:cv2.ROTATE_180,270:cv2.ROTATE_90_COUNTERCLOCKWISE}[degrees]) if degrees else im


def choose_pair(top, side, now, max_skew, max_age):
    """Newest available admissible pair; never reuse consumed frame indices."""
    candidates=[(t,s) for t in top for s in side if 0<=now-t.time_s<=max_age and 0<=now-s.time_s<=max_age and abs(t.time_s-s.time_s)<=max_skew]
    return max(candidates,key=lambda p:(min(p[0].time_s,p[1].time_s),-abs(p[0].time_s-p[1].time_s)),default=None)

class LatestCameraSource:
    def __init__(self,top_index,side_index,*,top_rotation=0,side_rotation=0,top_wh=None,side_wh=None,max_skew_ms=40,max_age_ms=250,timeout_s=5,buffer_size=4,capture_factory=None):
        if min(top_index,side_index)<0 or top_index==side_index:raise ValueError('Choose two distinct camera indices')
        if any(r not in (0,90,180,270) for r in (top_rotation,side_rotation)):raise ValueError('Invalid camera rotation')
        if not all(math.isfinite(x) and x>0 for x in (max_skew_ms,max_age_ms,timeout_s)) or buffer_size<1:raise ValueError('Invalid capture settings')
        self.indices=(top_index,side_index);self.rotations=(top_rotation,side_rotation);self.wh=(top_wh,side_wh)
        self.skew=max_skew_ms/1000;self.age=max_age_ms/1000;self.timeout=timeout_s
        self.factory=capture_factory or cv2.VideoCapture;self.stats=LiveStats();self.cv=Condition();self.stop=Event();self.origin=time.monotonic()
        self.buffers=[deque(maxlen=buffer_size),deque(maxlen=buffer_size)];self.threads=[];self.error=None;self.started=False;self.closed=False
        self.used=[-1,-1]
    def _worker(self,k):
        cap=None;name=('TOP','SIDE')[k];idx=0
        try:
            cap=self.factory(self.indices[k])
            if not cap.isOpened():raise RuntimeError(f'{name} Camera {self.indices[k]} cannot open')
            cap.set(cv2.CAP_PROP_BUFFERSIZE,1) # driver may ignore
            if self.wh[k]:
                w,h=self.wh[k]
                if self.rotations[k] in (90,270):w,h=h,w
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,w);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,h)
            while not self.stop.is_set():
                ok,im=cap.read();t=time.monotonic()-self.origin
                if not ok or im is None:raise RuntimeError(f'{name} camera disconnected/read failed')
                im=rotate(im,self.rotations[k])
                if self.wh[k] and tuple(im.shape[1::-1])!=tuple(self.wh[k]):raise RuntimeError(f'{name} calibration resolution mismatch: {im.shape[1::-1]} != {self.wh[k]}')
                with self.cv:
                    self.buffers[k].append(Frame(idx,t,im));idx+=1
                    if k==0:self.stats.top_read+=1
                    else:self.stats.side_read+=1
                    self.cv.notify_all()
        except Exception as exc:
            with self.cv:
                if not self.stop.is_set():self.error=str(exc);self.cv.notify_all()
        finally:
            if cap is not None:cap.release()
    def __enter__(self):
        if self.threads:raise RuntimeError('Source already started')
        self.origin=time.monotonic()
        for k in range(2):
            t=Thread(target=self._worker,args=(k,),daemon=True,name=f'capture-{k}');self.threads.append(t);t.start()
        return self
    def __iter__(self):
        if self.started or not self.threads:raise RuntimeError('Use one iterator in a context manager')
        self.started=True;return self
    def __next__(self):
        deadline=time.monotonic()+self.timeout
        with self.cv:
            while not self.stop.is_set():
                if self.error:raise RuntimeError(self.error)
                now=time.monotonic()-self.origin
                selected=choose_pair([f for f in self.buffers[0] if f.index>self.used[0]],[f for f in self.buffers[1] if f.index>self.used[1]],now,self.skew,self.age)
                if selected:
                    t,s=selected
                    self.stats.top_unpaired+=t.index-self.used[0]-1;self.stats.side_unpaired+=s.index-self.used[1]-1
                    self.used=[t.index,s.index];self.stats.paired+=1
                    pair=FramePair(t,s,0.)
                    self.stats.max_host_skew_ms=max(self.stats.max_host_skew_ms,abs(pair.skew_ms));self.stats.max_pair_age_ms=max(self.stats.max_pair_age_ms,(now-min(t.time_s,s.time_s))*1000)
                    return pair
                remain=deadline-time.monotonic()
                if remain<=0:
                    self.stats.rejected_live+=1;raise RuntimeError('No fresh paired camera frames (timeout/skew). Check cameras and USB bandwidth.')
                self.cv.wait(min(.1,remain))
        raise StopIteration
    def close(self):
        if self.closed:return
        self.closed=True;self.stop.set()
        with self.cv:self.cv.notify_all()
        for t in self.threads:t.join(timeout=2.)
        if any(t.is_alive() for t in self.threads):print('WARNING: camera driver read did not return; close program before reopening camera.',flush=True)
    def __exit__(self,*args):self.close()


def load_live_calibration(path,top_index,side_index):
    """No guessed D2 calibration; require explicitly measured live config."""
    import yaml
    import numpy as np
    c=yaml.safe_load(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(c,dict) or c.get('status')!='measured_live':raise ValueError('Use a measured_live camera calibration, not provisional D2 values.')
    def num(v):
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v):raise ValueError('Missing/non-finite calibration number')
        return v
    def bounds(box,wh):
        if not isinstance(box,list) or len(box)!=4 or any(type(x)!=int for x in box):raise ValueError('ROI must contain four integers')
        x,y,x2,y2=box;w,h=wh
        if not 0<=x<x2<=w or not 0<=y<y2<=h:raise ValueError('ROI outside calibrated image')
    for name,idx in [('top',top_index),('side',side_index)]:
        v=c[name];wh=v['resolution_wh']
        if type(v['camera_index'])!=int or v['camera_index']!=idx:raise ValueError(f'{name} camera index differs from calibration')
        if v['rotation_deg'] not in (0,90,180,270):raise ValueError('Invalid rotation')
        if len(wh)!=2 or any(type(x)!=int or x<=0 for x in wh):raise ValueError('Invalid resolution')
        bounds(v['motion_roi'] if name=='top' else v['roi'],wh)
    top,side=c['top'],c['side'];matrix=np.asarray(top['camera_matrix'],dtype=float);dist=np.asarray(top['dist_coeffs'],dtype=float)
    if matrix.shape!=(3,3) or not np.isfinite(matrix).all() or matrix[0,0]<=0 or matrix[1,1]<=0 or not np.allclose(matrix[2],[0,0,1]):raise ValueError('Invalid camera matrix')
    if dist.ndim!=1 or dist.size not in (4,5,8,12,14) or not np.isfinite(dist).all():raise ValueError('Invalid distortion coefficients')
    if not 0<=num(side['base_y'])<side['resolution_wh'][1]:raise ValueError('Invalid base_y')
    for v in [side['px_per_mm'],side['block_height_mm'],side['tolerance_mm'],c['max_reprojection_error_px']]:
        if num(v)<=0:raise ValueError('Calibration scale/tolerance must be positive')
    num(c['plate_surface_z_mm']);return c


def self_test():
    import numpy as np
    from tempfile import TemporaryDirectory
    import yaml
    im=np.zeros((20,30,3),np.uint8)
    t=[Frame(0,.8,im),Frame(1,.98,im)];s=[Frame(0,.81,im),Frame(1,.99,im)]
    assert choose_pair(t,s,1,.04,.25)==(t[1],s[1])
    assert choose_pair(t,s,2,.04,.25) is None
    assert choose_pair(t,[Frame(3,.90,im)],1,.04,.25) is None
    assert rotate(im,90).shape==(30,20,3)
    class Fake:
        def __init__(self,i):self.released=False
        def isOpened(self):return True
        def set(self,*args):return True
        def read(self):time.sleep(.015);return True,im.copy()
        def release(self):self.released=True
    with LatestCameraSource(0,1,capture_factory=Fake,timeout_s=1) as src:
        it=iter(src);p=next(it);time.sleep(.12);q=next(it)
        assert q.top.index>p.top.index and q.side.index>p.side.index
        assert src.stats.top_unpaired>0 and src.stats.side_unpaired>0
        assert abs(q.skew_ms)<=40
    assert not any(t.is_alive() for t in src.threads)
    class Bad(Fake):
        def read(self):return False,None
    try:
        with LatestCameraSource(0,1,capture_factory=Bad,timeout_s=.2) as src:next(iter(src))
    except RuntimeError:pass
    else:raise AssertionError('disconnect not reported')
    with TemporaryDirectory() as d:
        p=Path(d)/'c.yaml';p.write_text('status: provisional_d2_estimate')
        try:load_live_calibration(p,0,1)
        except ValueError:pass
        else:raise AssertionError('provisional calibration accepted')
        c={'status':'measured_live','top':{'camera_index':0,'rotation_deg':0,'resolution_wh':[30,20],'motion_roi':[0,0,30,20],'camera_matrix':[[30,0,15],[0,30,10],[0,0,1]],'dist_coeffs':[0]*5},'side':{'camera_index':1,'rotation_deg':0,'resolution_wh':[30,20],'roi':[0,0,30,20],'base_y':15,'px_per_mm':1,'block_height_mm':19.2,'tolerance_mm':6},'plate_surface_z_mm':0,'max_reprojection_error_px':2}
        p.write_text(yaml.safe_dump(c));assert load_live_calibration(p,0,1)==c
        try:load_live_calibration(p,1,0)
        except ValueError:pass
        else:raise AssertionError('wrong camera accepted')
    print('LIVE SOURCE SELF TEST OK: latest pairing, dropped frames, disconnect, close, calibration guard')
