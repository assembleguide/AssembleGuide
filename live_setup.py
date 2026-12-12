"""Guided first-use calibration and simple desktop launcher (Track 1 only).

No camera values are copied from recording calibration. User confirms physical
setup; measurements are captured on the chosen cameras. Runtime judge unchanged.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import math
import os
import shutil
import tempfile

import cv2
import numpy as np
import yaml

from live_camera import LatestCameraSource, rotate
from assembleguide.live_config import validate_calibration
from assembleguide.board.pose import load_board, _detector
from assembleguide.board.pose3d import CameraIntrinsics, solve_board_pose
from assembleguide.layer.calibration import CalibrationConfig, detect_plate
from assembleguide.layer.estimate import LayerConfig, estimate_layer
from assembleguide.layer.initialize import initialize_side_layer
from assembleguide.common.config import load_config
from assembleguide.common.design import load_blocks, load_design, resolve
from assembleguide.recog.d1_paths import find_d1_dir, read_d1_meta, resolve_d1_image

ROOT = Path(__file__).resolve().parent
DEFAULT_PROFILE = ROOT / 'configs/calibration/live.yaml'
MODEL_CANDIDATES = (ROOT / 'models/hand_landmarker.task', Path.home() / '.cache/assembleguide/hand_landmarker.task')
MAX_ERROR = 2.0  # team's existing webcam reprojection threshold, not a measurement
HEIGHT = 19.2  # board specification, not a guessed pixel scale
TOLERANCE = 6.0  # team layer tolerance

class Cancelled(Exception):
    pass


def camera_indices(top, side):
    top, side = int(top), int(side)
    if min(top, side) < 0 or top == side:
        raise ValueError('TOP과 SIDE에 서로 다른 카메라 번호를 선택하세요.')
    return top, side


def available_designs(root=ROOT):
    return sorted(p.stem for p in (root / 'designs').glob('D*.json'))



def gallery_designs(root=ROOT):
    """Read the same official designs used by the runtime, grouped by layer."""
    return sorted((load_design(root / 'designs' / (name + '.json'))
                   for name in available_designs(root)),
                  key=lambda d: (d['max_layer'], d['id']))


def gallery_thumbnail(design, blocks, width=216, height=108):
    """RGB preview matching mobile_web/ar.js (not a calibrated AR overlay)."""
    W, H = 480, 240
    cols, rows = design['plate']
    cell = min((W - 20) / cols, (H - 20) / rows)
    ox, oy = (W - cell * cols) / 2, (H - cell * rows) / 2
    img = np.full((H, W, 3), (232, 237, 242), np.uint8)
    def pt(x, y): return (round(x), round(y))
    cv2.rectangle(img, pt(ox, oy), pt(ox + cell * cols - 1, oy + cell * rows - 1), (83, 134, 85), -1)
    for y in range(rows):
        for x in range(cols):
            cv2.circle(img, pt(ox + (x + .5)*cell, oy + (y + .5)*cell), round(cell*.13), (129,167,124), -1, cv2.LINE_AA)
    colors = {'R': (207,69,72), 'B': (40,115,207), 'Y': (229,189,50)}
    for b in sorted(resolve(design, blocks), key=lambda b:b.layer):
        x, y = ox + b.x*cell, oy + b.y*cell
        w, h = b.sx*cell, b.sy*cell
        alpha = .55 if design['max_layer'] == 2 and b.layer == 1 else 1.
        for inset, color, thickness in [(1,colors[b.block[0]],-1),(2,(35,50,70),2)]:
            overlay = img.copy()
            if b.block == 'R2x2C':
                x0, y0 = pt(x+inset,y+inset)
                x1, y1 = pt(x+w-inset,y+h-inset)
                r = max(0, min(round(min(w-2*inset,h-2*inset)*.26), (x1-x0)//2, (y1-y0)//2))
                if r:
                    corners = [(x1-r,y0+r,270,360), (x1-r,y1-r,0,90),
                               (x0+r,y1-r,90,180), (x0+r,y0+r,180,270)]
                    pts = np.concatenate([cv2.ellipse2Poly((cx,cy),(r,r),0,a,z,5)
                                          for cx,cy,a,z in corners])
                    if thickness < 0:
                        cv2.fillConvexPoly(overlay, pts, color, cv2.LINE_AA)
                    else:
                        cv2.polylines(overlay, [pts], True, color, thickness, cv2.LINE_AA)
                else:
                    cv2.rectangle(overlay, (x0,y0), (x1,y1), color, thickness, cv2.LINE_AA)
            else:
                cv2.rectangle(overlay, pt(x+inset,y+inset), pt(x+w-inset,y+h-inset), color, thickness, cv2.LINE_AA)
            img = cv2.addWeighted(overlay,alpha,img,1-alpha,0)
    return cv2.resize(img,(width,height),interpolation=cv2.INTER_AREA)


def build_design_gallery(parent, selected, root=ROOT):
    """Clickable, image-only cards, with visible focus and selection."""
    import tkinter as tk
    blocks = load_blocks(root / 'configs/blocks.yaml')
    container = tk.Frame(parent, bg='#f3f6fa')
    cards = {}
    images = []
    def update(*_):
        for name, card in cards.items():
            active = selected.get() == name
            card.configure(bg='#eff5ff' if active else '#ffffff',
                           activebackground='#eff5ff',
                           highlightbackground='#1f5bc7' if active else '#dce5ef',
                           highlightcolor='#1f5bc7')
    for level in sorted({d['max_layer'] for d in gallery_designs(root)}):
        tk.Label(container,text=f'{level}층 조립',bg='#f3f6fa',fg='#314761',font=('Segoe UI',12,'bold')).pack(anchor='w',pady=(9,6))
        grid = tk.Frame(container,bg='#f3f6fa'); grid.pack(fill='x')
        for col in range(3): grid.columnconfigure(col,weight=1,uniform='design')
        for i,d in enumerate(d for d in gallery_designs(root) if d['max_layer']==level):
            rgb = gallery_thumbnail(d,blocks,184,92)
            # Tk's built-in PPM format avoids an additional image dependency.
            image = tk.PhotoImage(master=container,data=f'P6\n{rgb.shape[1]} {rgb.shape[0]}\n255\n'.encode()+rgb.tobytes(),format='PPM')
            images.append(image)
            name = d['id']
            card = tk.Button(grid,image=image,command=lambda n=name:selected.set(n),relief='flat',bd=0,
                             highlightthickness=2,padx=7,pady=7,takefocus=True,cursor='hand2')
            card.grid(row=i//3,column=i%3,sticky='ew',padx=(0,8),pady=(0,8)); cards[name]=card
    selection = tk.StringVar(master=container)
    tk.Label(container,textvariable=selection,bg='#f3f6fa',fg='#314761',font=('Segoe UI',10)).pack(anchor='w')
    def changed(*args):
        update(); selection.set('선택: '+selected.get() if selected.get() else '모양을 하나 선택해 주세요.')
    selected.trace_add('write',changed)
    container._gallery_images=images
    container._gallery_cards=cards
    changed()
    return container


def profile_indices(path):
    raw = yaml.safe_load(Path(path).read_text(encoding='utf-8-sig'))
    top, side = camera_indices(raw['top']['camera_index'], raw['side']['camera_index'])
    return top, side, validate_calibration(path, top, side)


# Expected failures of an absent, malformed or incompatible measured profile.
PROFILE_ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError)


def checked_profile(path, top, side, tr, sr):
    cal = validate_calibration(Path(path), top, side)
    if (tr, sr) != (cal['top']['rotation_deg'], cal['side']['rotation_deg']):
        raise ValueError('카메라 회전과 보정 파일이 다릅니다.')
    overrides = cal.get('layer_overrides')
    if overrides is None:
        overrides = {}
    if (not isinstance(overrides, dict)
            or overrides.get('auto_calibrate', True) is not True
            or overrides.get('source', 'side') not in ('side', 'both')):
        raise ValueError('SIDE 자동 보정이 활성화된 웹캠 보정 파일이 필요합니다.')
    return cal


def ensure_start_profile(read_profile, confirm_installation, measure):
    """One startup decision; never replace a measurement with guessed values.

    confirm_installation returns True (same setup), False (changed), or None
    (cancel). The guided measurement itself obtains consent and validates data.
    """
    try:
        cal = read_profile()
    except PROFILE_ERRORS:
        measure()
        return read_profile()
    same = confirm_installation()
    if same is None:
        raise Cancelled()
    if same:
        return cal
    measure()
    return read_profile()


def preflight_assets(data_dir=None, model=None, root=ROOT):
    """Webcam-specific asset checks, not the Railway phone preflight."""
    from scripts.railway_start import validate_registry
    cfg = load_config(root / 'configs/default.yaml', 'webcam')
    recog = cfg['recog']; b = recog['backbone']
    head = root / recog['head_path'].format(backbone=b)
    registry = root / recog['registry_path'].format(backbone=b)
    if model is None:
        model = next((p for p in MODEL_CANDIDATES if p.is_file() and p.stat().st_size), MODEL_CANDIDATES[-1])
    model = Path(model)
    errors = []
    for name, p in [('웹캠 Head', head), ('웹캠 Registry', registry), ('Hand 모델', model)]:
        if not p.is_file() or p.stat().st_size == 0:
            errors.append(f'{name} 없음: {p}')
    if registry.is_file() and registry.stat().st_size:
        try:
            names = validate_registry(registry)
            expected = {'B2x2','B2x4','R2x2','R2x4','Y2x2','Y2x8'}
            if not expected.issubset(names):
                raise ValueError('기존 6종 Registry 누락')
        except Exception as exc:
            errors.append(f'웹캠 Registry 오류: {exc}')
    data = None
    try:
        data = find_d1_dir(root, cfg['device']['new_block_dir'], explicit=data_dir)
        rows = read_d1_meta(data)
        for row in rows:
            resolve_d1_image(data, row['path'])
        if not {'B2x2S','R2x2S'}.issubset({r['block_id'] for r in rows}):
            raise ValueError('신규 블록 B2x2S/R2x2S 등록 이미지 누락')
    except (ValueError, OSError, KeyError) as exc:
        errors.append(f'웹캠 D1 등록 데이터: {exc}')
    if errors:
        raise ValueError('\n'.join(errors))
    return data, model


def marker_points(frame, board):
    corners, ids, _ = _detector(board['aruco']['dict']).detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return None
    found = {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.ravel())}
    wanted = sorted(board['marker_corners_mm'])
    if not all(i in found for i in wanted):
        return None
    obj = np.concatenate([board['marker_corners_mm'][i] for i in wanted])
    obj = np.column_stack([obj, np.zeros(len(obj))]).astype(np.float32)
    img = np.concatenate([found[i] for i in wanted]).astype(np.float32)
    return obj, img


def diverse_view(points, prior, min_distance=25.):
    return all(np.linalg.norm(points - v[1], axis=1).mean() >= min_distance for v in prior)


def fit_intrinsics(views, wh):
    """Fit multi-view intrinsics; reject weak pose diversity and large errors."""
    if len(views) < 12:
        raise ValueError('서로 다른 자세 12장 이상이 필요합니다.')
    obj, img = map(list, zip(*views))
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj, img, tuple(wh), None, None, flags=cv2.CALIB_FIX_K3)
    w, h = wh
    points = np.concatenate(img)
    coverage = np.ptp(points, axis=0) / [w, h]
    normals = np.array([cv2.Rodrigues(r)[0][:,2] for r in rvecs])
    tilt = max(float(np.linalg.norm(a-b)) for a in normals for b in normals)
    errors = []
    for o, i, r, t in zip(obj, img, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        errors.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1,2)-i)**2, axis=1)))))
    if not (np.isfinite(K).all() and np.isfinite(dist).all() and math.isfinite(rms)
            and rms <= MAX_ERROR and max(errors) <= MAX_ERROR * 1.5
            and min(coverage) >= .45 and tilt >= .25
            and .15*w <= K[0,0] <= 5*w and .15*h <= K[1,1] <= 5*h
            and .2*w <= K[0,2] <= .8*w and .2*h <= K[1,2] <= .8*h):
        raise ValueError('TOP 보정 신뢰도 부족: A4 마커판을 다양한 기울기와 화면 위치에서 다시 촬영하세요. (RMS %.2f px)' % rms)
    return K, dist.ravel(), float(rms)


def top_geometry(frame, board, K, dist):
    r = marker_points(frame, board)
    if r is None:
        raise ValueError('TOP 화면에서 ArUco 마커 4개가 모두 보여야 합니다.')
    pose = solve_board_pose(*r, CameraIntrinsics(K, dist))
    if not pose.ok or pose.reprojection_error_px > MAX_ERROR:
        raise ValueError('고정된 TOP 조립판의 재투영 오차가 너무 큽니다.')
    # ROI enclosing the marker sheet; conservative for hand gating.
    pts = r[1]; w, h = frame.shape[1::-1]
    lo = np.floor(pts.min(0)-12).astype(int); hi = np.ceil(pts.max(0)+12).astype(int)
    roi = [max(0,int(lo[0])), max(0,int(lo[1])), min(w,int(hi[0])+1), min(h,int(hi[1])+1)]
    return roi, float(pose.reprojection_error_px)


def plate_detection(frame):
    w,h = frame.shape[1::-1]
    cfg = CalibrationConfig(reference_base_x=w/2, frame_width=w, frame_height=h,
                            min_plate_width=max(60,round(300*w/1920)),
                            min_plate_area=max(1000,round(10000*w*h/(1920*1080))),
                            min_edge_points=max(30,round(100*w/1920)),
                            max_fit_rmse_px=max(1.5,3*h/1080))
    plate, reason = detect_plate(frame,cfg)
    if plate is None or abs(plate.slope) > .20:
        raise ValueError(f'SIDE 빈 초록 조립판 검출 실패/기울기 과다: {reason}')
    return plate


def side_box(empty, current, plate):
    """Use team's colour/difference layer detector to measure block upper edge."""
    if empty.shape != current.shape:
        raise ValueError('SIDE 촬영 해상도가 바뀌었습니다.')
    w,h = empty.shape[1::-1]; x,y,pw,ph = plate.bbox
    roi = (max(0,x-10), max(0,y-int(h*.35)), min(w,x+pw+10), min(h,y+ph+10))
    # Height classification is not used in this measurement pass. Only bbox.
    cfg = LayerConfig(base_y=float(y), px_per_mm=1., use_color_filter=True, min_area_px=100)
    r = estimate_layer(empty,current,cfg,roi)
    if r.bbox is None:
        raise ValueError('기준 블록 검출 실패: 손을 치우고 빨강 일반 블록을 확인하세요.')
    bx,by,bw,bh = r.bbox
    if not (roi[0] < bx and bx+bw < roi[2] and roi[1] < by and by+bh < roi[3] and bw >= 8 and bh >= 8):
        raise ValueError('기준 블록이 화면/측정 영역에 걸쳤습니다.')
    return r.bbox


def derive_side(empty, one, two, plate, box1, box2, index, rotation):
    """Derive scale from the difference of two known 19.2 mm levels.
    Both samples must be same depth/location and ordinary blocks, confirmed by operator.
    Match estimator's left-edge/slope convention, then verify a separate repeat capture.
    """
    w,h = empty.shape[1::-1]; x1,y1,bw1,bh1 = box1; x2,y2,bw2,bh2 = box2
    if abs(x2-x1)>max(4,.10*bw1) or not .70 <= bw2/bw1 <= 1.30:
        raise ValueError('1층과 2층 기준 블록 위치/폭이 다릅니다. 같은 자리에 쌓으세요.')
    slope = plate.slope
    scale = ((y1-slope*x1)-(y2-slope*x2))/HEIGHT
    if not math.isfinite(scale) or not .5 <= scale <= 15:
        raise ValueError('SIDE 높이 변화가 불충분하거나 비정상입니다.')
    x,y,pw,ph = plate.bbox; base_x = x+pw/2
    if not x+pw*.2 <= x1+bw1/2 <= x+pw*.8:
        raise ValueError('기준 블록을 조립판 가운데에 놓으세요.')
    base_y = y1 + HEIGHT*scale + slope*(base_x-x1)
    edge = plate.slope*base_x+plate.intercept
    if not 0<=base_y<edge<h or abs(base_y-y)>max(12,scale*12):
        raise ValueError('기준 블록과 초록판 경계의 높이 관계가 비정상입니다.')
    roi = [max(0,x-15), max(0,int(min(y,base_y)-scale*55-abs(slope)*pw/2)), min(w,x+pw+15), min(h,y+ph+15)]
    if roi[1] >= y2 or not roi[1] < roi[3]:
        raise ValueError('SIDE 화면 위쪽에 2층 공간이 부족합니다.')
    return dict(camera_index=index,rotation_deg=rotation,resolution_wh=[w,h],base_x=float(base_x),base_y=float(base_y),reference_edge_y=float(edge),px_per_mm=float(scale),block_height_mm=HEIGHT,tolerance_mm=TOLERANCE,roi=roi)


def check_side_sample(empty, sample, side, expected):
    cfg, _ = initialize_side_layer(empty, LayerConfig.from_config(side, {'use_color_filter':True}), {'source':'side'}, side)
    r = estimate_layer(empty,sample,cfg,tuple(side['roi']))
    if r.layer != expected or r.height_mm is None or abs(r.height_mm-expected*HEIGHT)>TOLERANCE/2:
        raise ValueError(f'SIDE 독립 확인 실패: {expected}층 예상, 측정 {r.height_mm} mm. 카메라 위치 및 기준 블록을 확인하세요.')
    return float(r.height_mm)


def save_profile(profile, target):
    """Validate complete measured profile before replacing existing local file."""
    target=Path(target); target.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.live-',suffix='.yaml',dir=target.parent); os.close(fd)
    tmp=Path(name)
    try:
        tmp.write_text(yaml.safe_dump(profile,allow_unicode=True,sort_keys=False),encoding='utf-8')
        validate_calibration(tmp,profile['top']['camera_index'],profile['side']['camera_index'])
        if target.exists():
            shutil.copy2(target,target.with_name(f'{target.stem}.backup-{datetime.now():%Y%m%d-%H%M%S-%f}.yaml'))
        os.replace(tmp,target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


@contextmanager
def open_camera(index, rotation, wh=None):
    cap=cv2.VideoCapture(index)
    try:
        if not cap.isOpened():
            raise ValueError(f'카메라 {index} 열기 실패')
        if wh:
            w,h=wh
            if rotation in (90,270): w,h=h,w
        else:
            w,h=1280,720
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,w); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,h)
        def read():
            ok, frame=cap.read()
            if not ok or frame is None: raise ValueError(f'카메라 {index} 영상 읽기 실패')
            frame=rotate(frame,rotation)
            if wh and tuple(frame.shape[1::-1])!=tuple(wh): raise ValueError('보정 해상도와 실제 영상이 다릅니다.')
            return frame
        yield read
    finally:
        cap.release()


def capture(read, title, evaluator, count=1):
    """Space collects a displayed frame; ESC/Q/window close cancels safely."""
    window='AssembleGuide calibration'; values=[]; wh=None
    cv2.namedWindow(window,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window,1000,650)
    status='SPACE: capture   ESC: cancel'
    try:
        while len(values)<count:
            frame=read(); current=tuple(frame.shape[1::-1]); wh=wh or current
            if current!=wh: raise ValueError('촬영 중 해상도가 변경되었습니다.')
            shown=frame.copy()
            cv2.putText(shown,f'{title} | {len(values)}/{count}',(12,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
            cv2.putText(shown,status,(12,56),cv2.FONT_HERSHEY_SIMPLEX,.58,(0,255,255),2)
            cv2.imshow(window,shown); key=cv2.waitKey(30)&255
            if key in (27,ord('q'),ord('Q')) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1: raise Cancelled()
            if key!=32: continue
            try:
                value=evaluator(frame,values)
            except ValueError as exc:
                print(exc,flush=True); status='Rejected. Adjust position and capture again.'; continue
            values.append(value); status='Accepted. Move target to another pose.'
        return values,wh
    finally:
        try: cv2.destroyWindow(window)
        except cv2.error: pass


def confirm_image(frame, bbox, prompt):
    window='AssembleGuide measurement check'; shown=frame.copy()
    x,y,w,h=map(int,bbox); cv2.rectangle(shown,(x,y),(x+w,y+h),(0,255,255),3)
    cv2.putText(shown,prompt,(10,28),cv2.FONT_HERSHEY_SIMPLEX,.58,(255,255,255),2)
    cv2.putText(shown,'ENTER: correct target   ESC: cancel',(10,55),cv2.FONT_HERSHEY_SIMPLEX,.58,(0,255,255),2)
    cv2.namedWindow(window,cv2.WINDOW_NORMAL); cv2.resizeWindow(window,1000,650)
    try:
        while True:
            cv2.imshow(window,shown); k=cv2.waitKey(30)&255
            if k in (10,13): return
            if k in (27,ord('q')) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1: raise Cancelled()
    finally:
        try: cv2.destroyWindow(window)
        except cv2.error: pass


def guided_calibration(parent, top, side, tr, sr, target):
    from tkinter import messagebox, simpledialog
    board=load_board(str(ROOT/'configs/board.yaml'))
    def ask(s):
        if not messagebox.askokcancel('최초 카메라 보정',s,parent=parent): raise Cancelled()
    ask('카메라를 고정하세요. TOP 카메라의 초점·줌 설정을 유지하세요.\nA4 마커 출력물을 여러 각도와 화면 위치로 기울이며 SPACE로 12장 촬영합니다.\n마커 4개가 모두 보이고 흔들림이 멈췄을 때 촬영하세요.')
    with open_camera(top,tr) as read:
        def view(frame,prior):
            r=marker_points(frame,board)
            if r is None or not diverse_view(r[1],prior): raise ValueError('마커 4개 또는 새로운 자세 필요')
            gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            if cv2.Laplacian(gray,cv2.CV_64F).var()<35: raise ValueError('흐린 영상')
            return r
        views,tw=capture(read,'TOP: tilt printed marker sheet',view,12)
        K,dist,rms=fit_intrinsics(views,tw)
        ask('A4 마커판을 작업 위치에 평평하게 놓고 초록 조립판을 정해진 위치에 놓으세요.\n블록과 손을 치운 뒤 SPACE를 누르세요. 이후 판과 카메라를 움직이지 마세요.')
        result,actual_tw=capture(read,'TOP: fixed empty board',lambda f,_:top_geometry(f,board,K,dist))
        if actual_tw!=tw: raise ValueError('TOP 보정 해상도와 작업 해상도가 다릅니다.')
        top_roi,pose_error=result[0]
    z=simpledialog.askfloat('판 높이 1회 측정','자로 A4 종이 표면에서 블록이 맞물리는 조립판 표면(돌기 제외)까지 높이(mm)를 재어 입력하세요.\n측정하지 않았다면 취소하세요.',minvalue=0.,maxvalue=50.,parent=parent)
    if z is None: raise Cancelled()
    ask('SIDE 카메라는 조립판의 긴 변이 수평에 가깝고 정면으로 보이도록 설치하세요.\n빈 초록판을 촬영합니다. 손과 다른 초록 물체를 치우고 SPACE를 누르세요.')
    with open_camera(side,sr) as read:
        samples,sw=capture(read,'SIDE: empty green board',lambda f,_:(f.copy(),plate_detection(f)))
        empty,plate=samples[0]; confirm_image(empty,plate.bbox,'Check empty green plate')
        def block_sample(prompt, title):
            ask(prompt+'\n손을 치운 뒤 SPACE로 촬영하세요.')
            out,_=capture(read,title,lambda f,_:(f.copy(),side_box(empty,f,plate)))
            f,box=out[0]; confirm_image(f,box,'Check red block bounds'); return f,box
        one,b1=block_sample('일반 빨강 듀플로 블록(R2x4 권장) 하나를 조립판 가운데 같은 깊이에 놓으세요.','SIDE: one level')
        two,b2=block_sample('같은 크기의 빨강 일반 블록을 바로 위에 하나 더 쌓으세요. 아래 블록은 움직이지 마세요.','SIDE: two levels')
        side_cal=derive_side(empty,one,two,plate,b1,b2,side,sr)
        # independent fresh sample at a second nearby position (same depth)
        verify1,_=block_sample('두 블록을 빼고 같은 깊이의 옆쪽 위치에 일반 빨강 블록 하나만 다시 놓으세요.','SIDE: check one level')
        h1=check_side_sample(empty,verify1,side_cal,1)
        verify2,_=block_sample('그 위에 같은 빨강 블록을 하나 더 놓으세요.','SIDE: check two levels')
        h2=check_side_sample(empty,verify2,side_cal,2)
        ask('블록을 모두 제거하세요. 마지막으로 빈 판을 확인합니다. SPACE를 누르세요.')
        final,_=capture(read,'SIDE: final empty board',lambda f,_:(f.copy(),plate_detection(f)))
        final_frame,final_plate=final[0]
        if final_frame.shape!=empty.shape: raise ValueError('SIDE 최종 확인 해상도가 다릅니다.')
        if abs(final_plate.edge_y-plate.edge_y)>3 or max(abs(a-b) for a,b in zip(final_plate.bbox,plate.bbox))>5:
            raise ValueError('보정 중 SIDE 카메라 또는 판이 움직였습니다.')
        confirm_image(final_frame,final_plate.bbox,'Confirm all blocks removed')
    profile=dict(status='measured_live',top=dict(camera_index=top,rotation_deg=tr,resolution_wh=list(tw),camera_matrix=K.tolist(),dist_coeffs=dist.tolist(),motion_roi=top_roi),side=side_cal,plate_surface_z_mm=float(z),max_reprojection_error_px=MAX_ERROR,measurement=dict(method='guided_live_v1',timestamp=datetime.now().isoformat(timespec='seconds'),top_views=len(views),top_rms_px=rms,fixed_top_error_px=pose_error,side_check_mm=[h1,h2]))
    if not messagebox.askokcancel('보정 결과',f'TOP RMS: {rms:.2f} px\nSIDE 확인: 1층 {h1:.1f} mm / 2층 {h2:.1f} mm\n이 장비 전용 설정을 저장할까요?',parent=parent): raise Cancelled()
    return save_profile(profile,target)


def preview_cameras(top,side,tr,sr,cal=None):
    """One bounded pair at a time, using same camera source as final launcher."""
    name='AssembleGuide TOP / SIDE (ESC to close)'
    opts=dict(top_rotation=tr,side_rotation=sr,max_skew_ms=40,max_age_ms=250)
    if cal:
        opts.update(top_wh=cal['top']['resolution_wh'],side_wh=cal['side']['resolution_wh'])
    try:
        with LatestCameraSource(top,side,**opts) as source:
            cv2.namedWindow(name,cv2.WINDOW_NORMAL); cv2.resizeWindow(name,1200,600)
            for pair in source:
                images=[]
                for label,frame in [('TOP',pair.top.image),('SIDE',pair.side.image)]:
                    w,h=frame.shape[1::-1]; canvas=cv2.resize(frame,(600,round(600*h/w)))
                    cv2.putText(canvas,f'{label} {w}x{h}',(8,24),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
                    images.append(canvas)
                height=max(im.shape[0] for im in images)
                images=[cv2.copyMakeBorder(im,0,height-im.shape[0],0,0,cv2.BORDER_CONSTANT,value=(0,0,0)) for im in images]
                cv2.imshow(name,np.hstack(images))
                if cv2.waitKey(20)&255 in (27,ord('q'),ord('Q')) or cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)<1: break
    finally:
        try: cv2.destroyWindow(name)
        except cv2.error: pass


def startup_error_hint(exc):
    """Report existing runtime guards; never retry with unchecked settings."""
    reason = str(exc).lower()
    if 'empty board confirmation cancelled' in reason:
        return None
    if 'layer calibration failed' in reason or 'calibration resolution mismatch' in reason:
        return ('조립을 중단했습니다. 카메라 해상도와 고정 위치, 빈 초록 조립판을 확인하세요.\n'
                '프로그램을 다시 실행하고 설치 상태가 달라졌다면 재보정을 진행하세요.')
    if ('camera' in reason and ('cannot open' in reason or 'disconnected' in reason or 'read failed' in reason)) or 'no fresh paired camera frames' in reason:
        return ('카메라 연결 또는 영상 수신을 확인하세요. TOP/SIDE 번호, USB 연결을 확인한 뒤 다시 실행하세요.')
    return None


def show_startup_error(exc):
    hint = startup_error_hint(exc)
    if hint is None:
        return
    import tkinter as tk
    from tkinter import messagebox
    try:
        root = tk.Tk()
        root.withdraw()
        try:
            messagebox.showerror('조립 실행 중단', hint + '\n\n' + str(exc), parent=root)
        finally:
            root.destroy()
    except tk.TclError:
        # Preserve the original exception and terminal logs even without a GUI.
        print(hint, flush=True)


def launch_gui():
    """Return existing launcher CLI args; cancellation never starts cameras/judge."""
    import tkinter as tk
    from tkinter import ttk, messagebox, filedialog
    root=tk.Tk(); root.title('AssembleGuide | 웹캠 조립')
    root.geometry(f'760x{min(900, root.winfo_screenheight()-100)}'); root.minsize(700,450)
    # A scrollable settings panel keeps start/advanced controls reachable on laptops.
    canvas=tk.Canvas(root,highlightthickness=0,bg='#f3f6fa'); scroll=ttk.Scrollbar(root,orient='vertical',command=canvas.yview)
    canvas.configure(yscrollcommand=scroll.set); scroll.pack(side='right',fill='y'); canvas.pack(side='left',fill='both',expand=True)
    frame=ttk.Frame(canvas,padding=20); window=canvas.create_window((0,0),window=frame,anchor='nw'); frame.columnconfigure(1,weight=1)
    frame.bind('<Configure>',lambda e:canvas.configure(scrollregion=canvas.bbox('all')))
    canvas.bind('<Configure>',lambda e:canvas.itemconfigure(window,width=e.width))
    def wheel(e):
        if isinstance(e.widget,(ttk.Combobox,ttk.Entry)): return
        canvas.yview_scroll(-1 if getattr(e,'delta',0)>0 or getattr(e,'num',0)==4 else 1,'units')
    root.bind_all('<MouseWheel>',wheel); root.bind_all('<Button-4>',wheel); root.bind_all('<Button-5>',wheel)
    top=tk.StringVar(value='0'); side=tk.StringVar(value='1'); tr=tk.StringVar(value='0'); sr=tk.StringVar(value='0')
    design=tk.StringVar(value='D01'); profile=tk.StringVar(value=str(DEFAULT_PROFILE)); data=tk.StringVar(value=''); model=tk.StringVar(value='')
    hand=tk.StringVar(value='settle'); parallel=tk.BooleanVar(value=False); advanced=tk.BooleanVar(value=False)
    status=tk.StringVar(value='카메라 두 대를 연결하고 조립 모양을 선택하세요.'); result=[]
    calibration_status=tk.StringVar(value='최초 보정 필요 · 조립 시작 시 자동 안내')
    ttk.Label(frame,text='AssembleGuide',font=('Segoe UI',23,'bold')).grid(row=0,column=0,columnspan=3,sticky='w')
    ttk.Label(frame,text='웹캠 TOP + SIDE  ·  Track 1',font=('Segoe UI',11)).grid(row=1,column=0,columnspan=3,sticky='w',pady=(0,15))
    def label(text,row): ttk.Label(frame,text=text).grid(row=row,column=0,sticky='w',pady=6,padx=(0,10))
    for row,name,var,rot in [(2,'상단 카메라 (TOP)',top,tr),(3,'측면 카메라 (SIDE)',side,sr)]:
        label(name,row); ttk.Combobox(frame,textvariable=var,values=[str(i) for i in range(8)],width=10).grid(row=row,column=1,sticky='w')
        ttk.Combobox(frame,textvariable=rot,values=['0','90','180','270'],state='readonly',width=7).grid(row=row,column=2,sticky='e')
    ttk.Label(frame,text='오른쪽 숫자는 영상 회전 각도(°)입니다. 기본 0°를 유지하세요.').grid(row=4,column=0,columnspan=3,sticky='w')
    gallery=build_design_gallery(frame,design); gallery.grid(row=5,column=0,columnspan=3,sticky='ew',pady=(12,8))
    def indices(): return (*camera_indices(top.get(),side.get()),int(tr.get()),int(sr.get()))
    def current_profile():
        i,j,r,s=indices()
        return checked_profile(profile.get(),i,j,r,s)
    def refresh_calibration(*_):
        try:
            current_profile()
        except PROFILE_ERRORS:
            calibration_status.set('보정 필요 · 조립 시작 시 자동 안내')
            cal_label.configure(foreground='#9a5800')
        else:
            calibration_status.set('저장된 보정값 있음 · 시작 시 자동 적용 및 확인')
            cal_label.configure(foreground='#207344')
    def load_fields():
        i,j,c=profile_indices(profile.get())
        checked_profile(profile.get(),i,j,c['top']['rotation_deg'],c['side']['rotation_deg'])
        top.set(str(i)); side.set(str(j)); tr.set(str(c['top']['rotation_deg'])); sr.set(str(c['side']['rotation_deg']))
        refresh_calibration()
        status.set('저장된 보정값을 불러왔습니다. 같은 카메라·해상도·초점·설치 위치에서만 재사용하세요.')
    def choose_profile():
        p=filedialog.askopenfilename(parent=root,title='이 장비에서 측정한 live.yaml 선택',filetypes=[('YAML','*.yaml *.yml')])
        if not p: return
        old=profile.get(); profile.set(p)
        try: load_fields()
        except Exception as e: profile.set(old); messagebox.showerror('보정 파일 오류',str(e),parent=root)
    def choose_data():
        p=filedialog.askdirectory(parent=root,title='웹캠용 d1_fixed 등록 폴더')
        if p: data.set(p)
    def choose_model():
        p=filedialog.askopenfilename(parent=root,title='Hand Landmarker 모델',filetypes=[('Task','*.task')])
        if p: model.set(p)
    def assets(): return preflight_assets(Path(data.get()) if data.get() else None,Path(model.get()) if model.get() else None)
    def guard(fn):
        def call():
            try: fn()
            except Cancelled: status.set('조립 시작을 취소했습니다.')
            except Exception as e:
                status.set('설정 확인이 필요합니다.'); messagebox.showerror('실행 준비 확인',str(e),parent=root)
        return call
    def calibrate():
        i,j,r,s=indices()
        status.set('안내에 따라 카메라를 보정합니다. 기존 파일은 성공 시에만 백업 및 교체됩니다.')
        root.update_idletasks()
        guided_calibration(root,i,j,r,s,DEFAULT_PROFILE); profile.set(str(DEFAULT_PROFILE)); load_fields()
    def preview():
        i,j,r,s=indices()
        try: c=current_profile()
        except Exception: c=None
        preview_cameras(i,j,r,s,c)
    def check():
        dp,mp=assets()
        try:
            current_profile()
            cal_status='보정 파일 형식 및 설정 일치 (실제 설치 확인 전)'
        except Exception:
            cal_status='최초 카메라 보정 필요 (장비 준비 후)'
        status.set(f'웹캠 자산 검사 통과: {dp.name} / {cal_status}\n실제 카메라/AI 추론은 아직 검증되지 않았습니다.')
    def start():
        i,j,r,s=indices(); dp,mp=assets()
        if design.get() not in available_designs(): raise ValueError('공식 조립 설계를 선택하세요.')
        def confirm_installation():
            return messagebox.askyesnocancel('카메라 설치 확인',
                '지난 보정과 같은 카메라, 위치, 해상도, 회전, 초점/줌 상태인가요?\n'
                '예: 기존 보정 사용 / 아니요: 새로 보정 / 취소: 시작하지 않음\n'
                '블록과 손을 치우고 빈 조립판에서 시작하세요.',parent=root)
        ensure_start_profile(current_profile,confirm_installation,calibrate)
        i,j,r,s=indices()
        result.extend(['--top-index',str(i),'--side-index',str(j),'--calibration',profile.get(),'--model',str(mp),'--design',design.get(),'--hand-version',hand.get(),'--data-dir',str(dp)])
        if parallel.get(): result.append('--parallel-hands')
        root.destroy()
    label('카메라 보정',6)
    cal_label=ttk.Label(frame,textvariable=calibration_status,wraplength=530)
    cal_label.grid(row=6,column=1,columnspan=2,sticky='w',pady=6)
    for var in (top,side,tr,sr,profile):
        var.trace_add('write',refresh_calibration)
    buttons=ttk.Frame(frame); buttons.grid(row=7,column=0,columnspan=3,sticky='ew',pady=10)
    ttk.Button(buttons,text='카메라 화면 확인',command=guard(preview)).pack(side='left',padx=(0,8))
    ttk.Button(buttons,text='사전 검사',command=guard(check)).pack(side='left')
    options=ttk.Frame(frame); options.columnconfigure(1,weight=1)
    def toggle():
        if advanced.get(): options.grid(row=9,column=0,columnspan=3,sticky='ew',pady=4)
        else: options.grid_remove()
    ttk.Checkbutton(frame,text='고급 설정 (필요할 때만)',variable=advanced,command=toggle).grid(row=8,column=0,columnspan=3,sticky='w')
    for row,text,var,choose in [(0,'웹캠 D1',data,choose_data),(1,'Hand 모델',model,choose_model)]:
        ttk.Label(options,text=text).grid(row=row,column=0,sticky='w'); ttk.Entry(options,textvariable=var).grid(row=row,column=1,sticky='ew',padx=6,pady=3); ttk.Button(options,text='찾기',command=choose).grid(row=row,column=2)
    ttk.Label(options,text='손 판정').grid(row=2,column=0,sticky='w'); ttk.Combobox(options,textvariable=hand,values=['settle','v4'],state='readonly',width=10).grid(row=2,column=1,sticky='w')
    ttk.Checkbutton(options,text='손 인식 병렬 처리 (실험용)',variable=parallel).grid(row=3,column=0,columnspan=3,sticky='w')
    ttk.Label(options,text='카메라 보정').grid(row=4,column=0,sticky='w',pady=5)
    ttk.Button(options,text='재보정',command=guard(calibrate)).grid(row=4,column=1,sticky='w',padx=6)
    ttk.Button(options,text='기존 보정 불러오기',command=choose_profile).grid(row=4,column=2,sticky='e')
    ttk.Label(frame,textvariable=status,wraplength=620).grid(row=10,column=0,columnspan=3,sticky='w',pady=12)
    ttk.Button(frame,text='실시간 조립 시작',command=guard(start)).grid(row=11,column=0,columnspan=3,sticky='ew',ipady=8)
    if DEFAULT_PROFILE.is_file():
        try: load_fields()
        except Exception as e: status.set('기존 보정값을 사용할 수 없습니다. 재보정이 필요합니다: '+str(e))
    refresh_calibration()
    root.mainloop(); return result
