"""Live-only launcher and camera inspection. No AI verdict in preview mode."""
from pathlib import Path
import sys
import subprocess
import threading
import queue
import time
import cv2
import numpy as np
from live_camera import LatestCameraSource,load_live_calibration


def probe(index):
    cap=cv2.VideoCapture(index)
    try:
        if not cap.isOpened():return False
        ok,im=cap.read();return bool(ok and im is not None)
    finally:cap.release()


def scan_cameras(limit=6):
    """Separate process per camera, timeout prevents blocking the GUI on driver errors."""
    found=[]
    for i in range(limit):
        try:
            r=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--probe',str(i)],capture_output=True,timeout=5)
            if r.returncode==0:found.append(i)
        except (subprocess.TimeoutExpired,OSError):pass
    return found


def tile(im,name,w=620,h=480):
    canvas=np.full((h,w,3),(40,30,23),np.uint8);ih,iw=im.shape[:2]
    scale=min((w-16)/iw,(h-50)/ih);nw,nh=max(1,round(iw*scale)),max(1,round(ih*scale));x=(w-nw)//2;y=38+(h-38-nh)//2
    canvas[y:y+nh,x:x+nw]=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_AREA if scale<=1 else cv2.INTER_CUBIC)
    cv2.putText(canvas,name,(12,26),cv2.FONT_HERSHEY_SIMPLEX,.68,(240,240,240),1,cv2.LINE_AA);return canvas


def camera_preview(top,side,tr=0,sr=0,skew=40,cal=None):
    name='AssembleGuide | Camera Check - Q to close'
    kw={}
    if cal:kw=dict(top_wh=cal['top']['resolution_wh'],side_wh=cal['side']['resolution_wh'])
    try:
        with LatestCameraSource(top,side,top_rotation=tr,side_rotation=sr,max_skew_ms=skew,**kw) as source:
            cv2.namedWindow(name,cv2.WINDOW_NORMAL);cv2.resizeWindow(name,1240,520)
            for pair in source:
                parts=[tile(f.image,f'{tag} Camera {idx} | {f.image.shape[1]} x {f.image.shape[0]}') for tag,idx,f in [('TOP',top,pair.top),('SIDE',side,pair.side)]]
                view=np.vstack([np.hstack(parts),np.full((44,1240,3),(40,30,23),np.uint8)])
                cv2.putText(view,f'Camera check only | host skew {pair.skew_ms:+.1f} ms | Q / Esc: close',(14,510),cv2.FONT_HERSHEY_SIMPLEX,.62,(170,215,245),1,cv2.LINE_AA)
                cv2.imshow(name,view);key=cv2.waitKey(1)&255
                if key in (27,ord('q'),ord('Q')) or cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)<1:break
            print('CAMERA CHECK:',source.stats,flush=True)
    finally:
        try:cv2.destroyWindow(name)
        except cv2.error:pass


def confirm_empty(pair):
    """Display the exact frame pair to be retained as empty reference."""
    name='AssembleGuide | Confirm Empty Board'
    view=np.vstack([np.hstack([tile(pair.top.image,'TOP - reference'),tile(pair.side.image,'SIDE - reference')]),np.full((58,1240,3),(40,30,23),np.uint8)])
    cv2.putText(view,'Both boards empty? Keep board still. ENTER = confirm, ESC = cancel.',(12,514),cv2.FONT_HERSHEY_SIMPLEX,.66,(170,215,245),1,cv2.LINE_AA)
    try:
        cv2.namedWindow(name,cv2.WINDOW_NORMAL);cv2.resizeWindow(name,1240,538);cv2.imshow(name,view)
        while True:
            k=cv2.waitKey(50)&255
            if k in (10,13):return True
            if k in (27,ord('q'),ord('Q')) or cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)<1:return False
    finally:cv2.destroyWindow(name)


def launch(root_path):
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox
    root=tk.Tk();root.title('AssembleGuide | Live Camera');root.geometry('760x630');root.minsize(690,590);root.configure(bg='#171e28')
    style=ttk.Style(root);style.theme_use('clam');style.configure('Live.TFrame',background='#171e28');style.configure('Live.TLabel',background='#171e28',foreground='#e9eef6');style.configure('Live.TButton',padding=7)
    frame=ttk.Frame(root,padding=22,style='Live.TFrame');frame.pack(fill='both',expand=True);frame.columnconfigure(1,weight=1)
    top=tk.StringVar(value='0');side=tk.StringVar(value='1');tr=tk.StringVar(value='0');sr=tk.StringVar(value='0');design=tk.StringVar(value='D01');cal=tk.StringVar(value=str(root_path/'configs/calibration/live.yaml'));status=tk.StringVar(value='카메라 검색 또는 인덱스 직접 입력');participant=tk.StringVar(value='DEV_TEST');upload=tk.BooleanVar(value=False);result=[];scanq=queue.Queue()
    def label(text,row,col=0,span=1,**kwargs):ttk.Label(frame,text=text,style='Live.TLabel',**kwargs).grid(row=row,column=col,columnspan=span,sticky='w',pady=5)
    label('AssembleGuide',0,0,3,font=('Segoe UI',24,'bold'));label('Real-time AR Assembly · Live Camera',1,0,3,font=('Segoe UI',11))
    boxes=[]
    for row,name,var,rot in [(2,'TOP Camera',top,tr),(3,'SIDE Camera',side,sr)]:
        label(name,row);box=ttk.Combobox(frame,textvariable=var,values=['0','1','2','3','4','5']);box.grid(row=row,column=1,sticky='ew',padx=12,pady=7);boxes.append(box)
        ttk.Combobox(frame,textvariable=rot,values=['0','90','180','270'],width=7,state='readonly').grid(row=row,column=2)
    label('오른쪽 숫자: 영상 회전 각도 (시계 방향)',4,0,3)
    def poll_scan():
        try:found=scanq.get_nowait()
        except queue.Empty:root.after(150,poll_scan);return
        scanbtn.configure(state='normal');status.set('발견: '+(', '.join(map(str,found)) if found else '없음 — 연결 및 권한 확인'))
        if found:
            for b in boxes:b.configure(values=[str(i) for i in found])
            top.set(str(found[0]));side.set(str(found[1]) if len(found)>1 else '')
    def scan():
        scanbtn.configure(state='disabled');status.set('카메라 검색 중… (0~5)')
        threading.Thread(target=lambda:scanq.put(scan_cameras()),daemon=True).start();root.after(150,poll_scan)
    scanbtn=ttk.Button(frame,text='카메라 검색',command=scan,style='Live.TButton');scanbtn.grid(row=5,column=0,sticky='ew',pady=6)
    ttk.Label(frame,textvariable=status,style='Live.TLabel').grid(row=5,column=1,columnspan=2,sticky='w',padx=12)
    label('Assembly Design',6);ttk.Combobox(frame,textvariable=design,values=['D01','D02'],state='readonly').grid(row=6,column=1,sticky='ew',padx=12)
    label('D01: 5단계 단층 / D02: 6단계 다층 (검증 필요)',7,0,3)
    label('Camera Calibration',8);ttk.Entry(frame,textvariable=cal).grid(row=8,column=1,sticky='ew',padx=12)
    def choose():
        p=filedialog.askopenfilename(parent=root,filetypes=[('YAML calibration','*.yaml *.yml')]);
        if p:cal.set(p)
    ttk.Button(frame,text='찾기',command=choose).grid(row=8,column=2,sticky='ew')
    def values():
        if scanbtn.instate(['disabled']):raise ValueError('카메라 검색이 끝난 후 실행하세요.')
        t,s=int(top.get()),int(side.get());a,b=int(tr.get()),int(sr.get())
        if min(t,s)<0 or t==s:raise ValueError('서로 다른 TOP/SIDE 카메라를 선택하세요.')
        return t,s,a,b
    def preview():
        try:
            t,s,a,b=values();c=None
            try:c=load_live_calibration(cal.get(),t,s)
            except Exception:pass
            if c and (a!=c['top']['rotation_deg'] or b!=c['side']['rotation_deg']):c=None
            root.withdraw();camera_preview(t,s,a,b,cal=c)
        except Exception as exc:messagebox.showerror('카메라 확인 실패',str(exc),parent=root)
        finally:root.deiconify()
    def begin():
        try:
            t,s,a,b=values();c=load_live_calibration(cal.get(),t,s)
            if a!=c['top']['rotation_deg'] or b!=c['side']['rotation_deg']:raise ValueError('선택한 회전 각도가 보정 파일과 다릅니다.')
            if not (root_path/'designs'/f'{design.get()}.json').is_file():raise ValueError('설계 파일이 없습니다.')
            if design.get()=='D02' and not messagebox.askyesno('D02','D02 다층 조립은 아직 통합 검증 전입니다. 실험으로 진행할까요?',parent=root):return
            from experiment_log import participant_id
            pid=participant_id(participant.get().strip())
            result.extend(['--participant',pid]+(['--upload'] if upload.get() else [])+['--top-index',str(t),'--side-index',str(s),'--design',design.get(),'--calibration',cal.get(),'--preview','--parallel-hands']);root.destroy()
        except Exception as exc:messagebox.showerror('조립 시작 불가',f'{exc}\n실측 보정 파일이 없으면 카메라 확인만 가능합니다.',parent=root)
    ttk.Button(frame,text='카메라 확인 (AI 판정 없음)',command=preview,style='Live.TButton').grid(row=9,column=0,columnspan=3,sticky='ew',pady=(14,6))
    ttk.Button(frame,text='Start Assembly',command=begin,style='Live.TButton').grid(row=10,column=0,columnspan=3,sticky='ew',pady=6)
    label('실측 보정값 필요 · 카메라 이동 후 재보정 · 녹화 영상 메뉴 없음',11,0,3)
    label('Participant ID',12);ttk.Entry(frame,textvariable=participant).grid(row=12,column=1,sticky='ew',padx=12)
    ttk.Checkbutton(frame,text='Upload pending logs after session (optional)',variable=upload).grid(row=13,column=0,columnspan=3,sticky='w',pady=6)
    root.mainloop();return result

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--probe':raise SystemExit(0 if probe(int(sys.argv[2])) else 1)
