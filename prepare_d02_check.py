"""Developer-only visual time alignment for D02 recordings; no AI or calibration."""
import argparse
from pathlib import Path
import math
import cv2
import numpy as np
from preview_d2_frames import read_frames,tile,save_jpg


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--top',required=True);p.add_argument('--side',required=True);p.add_argument('--side-offset',type=float,default=0);p.add_argument('--interval',type=float,default=1);p.add_argument('--output',type=Path,default=Path('runs/realtime/d02_sync.jpg'));a=p.parse_args()
    if not math.isfinite(a.side_offset) or not math.isfinite(a.interval) or a.interval<=0:p.error('Invalid time values')
    durations=[]
    for name in (a.top,a.side):
        cap=cv2.VideoCapture(str(Path(name).resolve()))
        try:
            if not cap.isOpened():raise RuntimeError(f'Cannot open {name}')
            fps=cap.get(cv2.CAP_PROP_FPS);count=cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if fps<=0 or count<=0:raise RuntimeError('Invalid video metadata')
            durations.append((count-1)/fps)
        finally:cap.release()
    # Only show common time range, including first admissible pair.
    lo=max(0.,-a.side_offset);hi=min(durations[0],durations[1]-a.side_offset)
    if hi<lo:raise ValueError('No overlapping video time')
    step=max(a.interval,(hi-lo)/28)
    times=[lo+i*step for i in range(int((hi-lo)/step)+1)]
    if hi-times[-1]>.1:times.append(hi)
    tf,top=read_frames(a.top,times);sf,side=read_frames(a.side,[t+a.side_offset for t in times])
    rows=[]
    for (ti,t),(si,s) in zip(top,side):
        rows.append(np.hstack([tile(t,f'TOP {ti/tf:.3f}s',360,265),tile(s,f'SIDE {si/sf:.3f}s',360,265)]))
    a.output.parent.mkdir(parents=True,exist_ok=True);save_jpg(a.output,np.vstack(rows));print('SAVED:',a.output.resolve());print('Visual alignment only; offset and calibration are not physically verified.')

if __name__=='__main__':main()
