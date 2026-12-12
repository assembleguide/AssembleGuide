from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
import pytest
import yaml

import app_live_integrated
import live_setup as setup
from assembleguide.live_config import validate_calibration


def test_gui_cancel_does_not_start_runtime():
    with patch('live_setup.launch_gui',return_value=[]), patch('app_live_integrated.LatestCameraSource') as cam, patch('app_live_integrated.run_app') as app:
        app_live_integrated.main(['--gui'])
        cam.assert_not_called(); app.assert_not_called()


def test_gui_forwards_cli(tmp_path):
    model=tmp_path/'hand.task'; model.touch()
    cal={'top':{'rotation_deg':0,'resolution_wh':[1280,720]},'side':{'rotation_deg':0,'resolution_wh':[1280,720]}}
    args=['--top-index','2','--side-index','0','--calibration','unused.yaml','--model',str(model),'--design','D02','--parallel-hands','--hand-version','v4']
    with patch('live_setup.launch_gui',return_value=args), patch('app_live_integrated.validate_calibration',return_value=cal), patch('app_live_integrated.LatestCameraSource') as cam, patch('app_live_integrated.run_app') as app:
        app_live_integrated.main([])
        cam.assert_called_once(); app.assert_called_once()
        forwarded=app.call_args.args[0]
        assert '--parallel-hands' in forwarded and 'webcam' in forwarded and 'v4' in forwarded and 'D02' in forwarded


def test_camera_indices_and_designs():
    assert setup.camera_indices('2','0')==(2,0)
    with pytest.raises(ValueError): setup.camera_indices(0,0)
    with pytest.raises(ValueError): setup.camera_indices(-1,0)
    assert setup.available_designs()==['D01','D02','D03','D04','D05','D06']


def synthetic_side():
    empty=np.zeros((720,1280,3),np.uint8)
    empty[400:430,400:900]=(0,180,0)
    def sample(x,top):
        image=empty.copy(); image[top:400,x:x+130]=(0,0,230); return image
    return empty,sample


def test_side_measured_and_independent_check():
    empty,sample=synthetic_side(); plate=setup.plate_detection(empty)
    one=sample(580,352); two=sample(580,304)
    b1=setup.side_box(empty,one,plate); b2=setup.side_box(empty,two,plate)
    side=setup.derive_side(empty,one,two,plate,b1,b2,1,0)
    assert side['px_per_mm']==pytest.approx(2.5)
    assert side['base_y']==pytest.approx(400)
    assert setup.check_side_sample(empty,sample(680,352),side,1)==pytest.approx(19.2)
    assert setup.check_side_sample(empty,sample(680,304),side,2)==pytest.approx(38.4)
    with pytest.raises(ValueError): setup.check_side_sample(empty,sample(680,352),side,2)
    with pytest.raises(ValueError): setup.derive_side(empty,one,one,plate,b1,b1,1,0)
    with pytest.raises(ValueError): setup.derive_side(empty,one,two,plate,b1,(b2[0]+70,*b2[1:]),1,0)


def test_intrinsics_fit_synthetic():
    board=setup.load_board(str(setup.ROOT/'configs/board.yaml'))
    obj=np.concatenate([board['marker_corners_mm'][i] for i in sorted(board['marker_corners_mm'])]); obj=np.column_stack([obj,np.zeros(len(obj))]).astype(np.float32)
    K=np.array([[900.,0,640],[0,900,360],[0,0,1.]])
    views=[]
    for i in range(16):
        r=np.array([-.35+.14*(i%5),-.38+.19*(i//4),.03*(i%3)],dtype=float)
        t=np.array([-175.+42*(i%4),-105.+30*(i//4),430.+20*(i%3)],dtype=float)
        img=cv2.projectPoints(obj,r,t,K,np.zeros(5))[0].reshape(-1,2).astype(np.float32)
        views.append((obj,img))
    out,dist,rms=setup.fit_intrinsics(views,(1280,720))
    assert rms<.01 and np.allclose(out,K,atol=.2)
    with pytest.raises(ValueError): setup.fit_intrinsics(views[:5],(1280,720))
    assert not setup.diverse_view(views[0][1],views)


def test_profile_saved_only_after_validation_and_backup(tmp_path):
    empty,sample=synthetic_side(); p=setup.plate_detection(empty)
    one=sample(580,352); two=sample(580,304)
    side=setup.derive_side(empty,one,two,p,setup.side_box(empty,one,p),setup.side_box(empty,two,p),1,0)
    profile={'status':'measured_live','top':{'camera_index':0,'rotation_deg':0,'resolution_wh':[1280,720],'motion_roi':[10,10,1270,710],'camera_matrix':[[900.,0,640],[0,900.,360],[0,0,1]],'dist_coeffs':[0.]*5},'side':side,'plate_surface_z_mm':4.,'max_reprojection_error_px':2.}
    target=tmp_path/'live.yaml'
    setup.save_profile(profile,target); original=target.read_bytes()
    with pytest.raises(ValueError): setup.save_profile({**profile,'status':'unmeasured'},target)
    assert target.read_bytes()==original
    setup.save_profile({**profile,'plate_surface_z_mm':5.},target)
    assert validate_calibration(target,0,1)['plate_surface_z_mm']==5.
    assert list(tmp_path.glob('live.backup-*.yaml'))[0].read_bytes()==original
    assert not list(tmp_path.glob('.live-*'))


def test_webcam_asset_preflight_does_not_accept_phone_only(tmp_path):
    import shutil
    (tmp_path/'configs').mkdir()
    for name in ['default.yaml','device_webcam.yaml']:
        shutil.copy2(setup.ROOT/'configs'/name,tmp_path/'configs'/name)
    cfg=setup.load_config(tmp_path/'configs/default.yaml','webcam')
    rc=cfg['recog']; b=rc['backbone']
    head=tmp_path/rc['head_path'].format(backbone=b)
    registry=tmp_path/rc['registry_path'].format(backbone=b)
    hand=tmp_path/'hand.task'; hand.write_bytes(b'test')
    # A phone-only data directory must not be silently substituted for webcam D1.
    phone=tmp_path/'data/d1'; phone.mkdir(parents=True)
    (phone/'meta.csv').write_text('path,block_id,placement,area_mm2\na.jpg,B2x2S,p1,100\n',encoding='utf-8')
    with pytest.raises(ValueError,match='웹캠 Head'):
        setup.preflight_assets(model=hand,root=tmp_path)
    head.parent.mkdir(parents=True); head.write_bytes(b'test')
    registry.parent.mkdir(parents=True)
    vals={'_tag':np.array('test')}
    for name in ['B2x2','B2x4','R2x2','R2x4','Y2x2','Y2x8']:
        vals[name+'/hue']=np.array([1.]); vals[name+'/log_area']=np.array([1.])
    np.savez(registry,**vals)
    d1=tmp_path/'data/d1_fixed'; d1.mkdir()
    (d1/'meta.csv').write_text('path,block_id,placement,area_mm2\na.jpg,B2x2S,p1,100\nb.jpg,R2x2S,p2,100\n',encoding='utf-8')
    for name in ['a.jpg','b.jpg']: (d1/name).write_bytes(b'test')
    assert setup.preflight_assets(model=hand,root=tmp_path)==(d1,hand)


def test_gallery_uses_official_designs_and_web_colors():
    from assembleguide.common.design import load_blocks, resolve
    designs=setup.gallery_designs()
    assert [(d['id'],d['max_layer']) for d in designs]==[('D01',1),('D02',2),('D03',2),('D04',2),('D05',2),('D06',2)]
    assert any(s['block']=='R2x2C' for s in designs[-1]['steps'])
    blocks=load_blocks(setup.ROOT/'configs/blocks.yaml')
    for d in designs:
        img=setup.gallery_thumbnail(d,blocks,480,240)
        assert img.shape==(240,480,3) and img.dtype==np.uint8
        assert tuple(img[0,0])==(232,237,242)
        # topmost block is drawn fully opaque, away from the border
        b=sorted(resolve(d,blocks),key=lambda b:b.layer)[-1]
        cell=220/6; x=round(20+(b.x+b.sx/2)*cell); y=round(10+(b.y+b.sy/2)*cell)
        assert tuple(img[y,x])=={'R':(207,69,72),'B':(40,115,207),'Y':(229,189,50)}[b.block[0]]


def test_gallery_cards_select_design_without_camera():
    import tkinter as tk
    try: root=tk.Tk()
    except tk.TclError: pytest.skip('GUI display unavailable')
    try:
        selected=tk.StringVar(root,value='D01'); widget=setup.build_design_gallery(root,selected)
        widget.pack(); root.update_idletasks()
        assert list(widget._gallery_cards)==['D01','D02','D03','D04','D05','D06']
        widget._gallery_cards['D05'].invoke(); root.update_idletasks()
        assert selected.get()=='D05'
        assert widget._gallery_cards['D05'].cget('highlightbackground')=='#1f5bc7'
        assert widget._gallery_cards['D01'].cget('highlightbackground')=='#dce5ef'
        widget._gallery_cards['D06'].invoke(); root.update_idletasks()
        assert selected.get()=='D06'
        assert widget._gallery_cards['D06'].cget('highlightbackground')=='#1f5bc7'
        assert widget._gallery_cards['D05'].cget('highlightbackground')=='#dce5ef'
    finally: root.destroy()


@pytest.mark.parametrize('same', [True, False, None])
def test_start_profile_existing_installation(same):
    from unittest.mock import Mock
    profile={'measured': True}
    read=Mock(return_value=profile)
    confirm=Mock(return_value=same)
    measure=Mock()
    if same is None:
        with pytest.raises(setup.Cancelled):
            setup.ensure_start_profile(read,confirm,measure)
    else:
        assert setup.ensure_start_profile(read,confirm,measure) is profile
    assert read.call_count==(2 if same is False else 1)
    confirm.assert_called_once()
    assert measure.call_count==(1 if same is False else 0)


@pytest.mark.parametrize('failure',[FileNotFoundError('missing'),ValueError('bad'),yaml.YAMLError('bad yaml')])
def test_start_profile_missing_or_invalid_automatically_guides(failure):
    from unittest.mock import Mock
    measured={'measured':True}
    read=Mock(side_effect=[failure,measured]); confirm=Mock(); measure=Mock()
    assert setup.ensure_start_profile(read,confirm,measure)==measured
    confirm.assert_not_called(); measure.assert_called_once(); assert read.call_count==2


def test_start_profile_failed_or_cancelled_measurement_never_reuses():
    from unittest.mock import Mock
    read=Mock(side_effect=FileNotFoundError); confirm=Mock()
    for failure in [setup.Cancelled(), ValueError('bad measurement')]:
        measure=Mock(side_effect=failure)
        with pytest.raises(type(failure)):
            setup.ensure_start_profile(read,confirm,measure)
        confirm.assert_not_called(); measure.assert_called_once()
    # New file is always checked again; no success without validation.
    with pytest.raises(FileNotFoundError):
        setup.ensure_start_profile(read,confirm,Mock())


def test_checked_profile_preserves_rotation_and_auto_calibration():
    cal={'top':{'rotation_deg':0},'side':{'rotation_deg':90}}
    with patch('live_setup.validate_calibration',return_value=cal) as validate:
        assert setup.checked_profile('live.yaml',0,1,0,90) is cal
        validate.assert_called_once_with(Path('live.yaml'),0,1)
        with pytest.raises(ValueError): setup.checked_profile('live.yaml',0,1,0,0)
        for overrides in [{'auto_calibrate':False},{'source':'top'},{'auto_calibrate':'false'},[]]:
            cal['layer_overrides']=overrides
            with pytest.raises(ValueError): setup.checked_profile('live.yaml',0,1,0,90)


def test_runtime_error_hints_distinguish_calibration_and_camera():
    assert '재보정' in setup.startup_error_hint(RuntimeError('Layer calibration failed: plate_not_found'))
    assert '재보정' in setup.startup_error_hint(RuntimeError('TOP calibration resolution mismatch: 1 != 2'))
    assert 'USB' in setup.startup_error_hint(RuntimeError('SIDE camera disconnected/read failed'))
    assert setup.startup_error_hint(RuntimeError('Empty board confirmation cancelled')) is None
    assert setup.startup_error_hint(RuntimeError('Model load failure')) is None


def test_gui_calibration_controls_hidden_until_advanced(tmp_path,monkeypatch):
    import tkinter as tk
    from tkinter import ttk
    try: probe=tk.Tk()
    except tk.TclError: pytest.skip('GUI display unavailable')
    probe.destroy()
    monkeypatch.setattr(setup,'DEFAULT_PROFILE',tmp_path/'missing.yaml')
    seen=[]
    def descendants(w):
        for child in w.winfo_children():
            yield child
            yield from descendants(child)
    def inspect(root):
        root.update_idletasks()
        widgets=list(descendants(root))
        by_text={w.cget('text'):w for w in widgets if isinstance(w,(ttk.Button,ttk.Checkbutton))}
        seen.append(not by_text['재보정'].winfo_ismapped())
        seen.append(not by_text['기존 보정 불러오기'].winfo_ismapped())
        seen.append(by_text['실시간 조립 시작'].winfo_ismapped())
        by_text['고급 설정 (필요할 때만)'].invoke(); root.update_idletasks()
        seen.append(bool(by_text['재보정'].winfo_ismapped()))
        seen.append(bool(by_text['기존 보정 불러오기'].winfo_ismapped()))
        root.destroy()
    monkeypatch.setattr(tk.Tk,'mainloop',inspect)
    assert setup.launch_gui()==[]
    assert seen==[True]*5


def test_gui_runtime_failure_keeps_original_exception(tmp_path):
    model=tmp_path/'hand.task'; model.touch()
    cal={'top':{'rotation_deg':0,'resolution_wh':[1280,720]},'side':{'rotation_deg':0,'resolution_wh':[1280,720]}}
    args=['--top-index','0','--side-index','1','--calibration','unused.yaml','--model',str(model)]
    failure=RuntimeError('Layer calibration failed: plate_not_found')
    with patch('live_setup.launch_gui',return_value=args), patch('app_live_integrated.validate_calibration',return_value=cal), patch('app_live_integrated.LatestCameraSource'), patch('app_live_integrated.run_app',side_effect=failure), patch('live_setup.show_startup_error') as hint:
        with pytest.raises(RuntimeError) as e:
            app_live_integrated.main([])
        assert e.value is failure
        hint.assert_called_once_with(failure)
        hint.reset_mock()
        with pytest.raises(RuntimeError): app_live_integrated.main(args)
        hint.assert_not_called()


def test_gallery_rounded_block_only():
    from copy import deepcopy
    from assembleguide.common.design import load_blocks, resolve
    d = next(d for d in setup.gallery_designs() if d['id']=='D06')
    blocks = load_blocks(setup.ROOT/'configs/blocks.yaml')
    p = next(b for b in resolve(d,blocks) if b.block=='R2x2C')
    square = deepcopy(d)
    for s in square['steps']:
        if s['block']=='R2x2C': s['block']='R2x2'
    rounded = setup.gallery_thumbnail(d,blocks,480,240)
    plain = setup.gallery_thumbnail(square,blocks,480,240)
    yy, xx = np.where(np.any(rounded != plain, axis=2))
    assert len(xx)>0
    cell=220/6
    x,y=20+p.x*cell,10+p.y*cell
    assert xx.min()>=int(x)-1 and xx.max()<=int(x+p.sx*cell)+1
    assert yy.min()>=int(y)-1 and yy.max()<=int(y+p.sy*cell)+1
    assert np.array_equal(rounded[round(y+p.sy*cell/2),round(x+p.sx*cell/2)],plain[round(y+p.sy*cell/2),round(x+p.sx*cell/2)])
