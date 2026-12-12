"""Deferred upload of pending events using existing API; never inside capture loop."""
import argparse
from pathlib import Path
import json
from experiment_log import write_json,participant_id
from replay_d2_to_server import request


def upload_pending(out,api):
    out=Path(out);source=json.loads((out/'api_pending.json').read_text(encoding='utf-8'));path=out/'api_receipt.json'
    if path.exists():
        raise RuntimeError('Receipt already exists; inspect it before any manual retry to avoid duplicates.')
    base=api.rstrip('/');receipt={'session_id':None,'records':[],'readback_ok':False,'assembly_verdict':'pending','error':None}
    if request(base,'/health').get('status')!='ok':raise RuntimeError('API health check failed')
    # Save intent before POST; an ambiguous timeout must not be retried blindly.
    write_json(path,receipt)
    try:
        sid=request(base,'/sessions',{'design_id':source['design_id'],'participant':participant_id(source['participant_id']),'mode':'ar'})['session_id'];receipt['session_id']=sid;write_json(path,receipt)
        for rec in source['records']:
            e=dict(rec['event'],session_id=sid,verdict='pending',error_type=None)
            res=request(base,f'/sessions/{sid}/steps',e)
            if res['session_id']!=sid:raise RuntimeError('Session ID mismatch')
            receipt['records'].append(dict(rec,event=e,event_id=res['event_id']));write_json(path,receipt)
        saved=request(base,f'/sessions/{sid}/steps')
        receipt['readback_ok']=len(saved)==len(receipt['records']) and all(row['event_id']==rec['event_id'] and all(row.get(k)==v for k,v in rec['event'].items()) for row,rec in zip(saved,receipt['records']))
        if not receipt['readback_ok']:raise RuntimeError('Readback mismatch')
    except Exception as exc:
        receipt['error']=str(exc);raise
    finally:write_json(path,receipt)
    return receipt


def mock_spool(out):
    # Synthetic integration only; separate participant and database.
    records=[]
    for i,(step,v) in enumerate([(1,'CORRECT'),(2,'WRONG_POSITION'),(2,'CORRECT'),(3,'UNKNOWN')],1):
        e=dict(method='final',step=step,t=float(i),state='judge',hand_present=False,pred_block=None,pred_score=None,pred_x_mm=None,pred_y_mm=None,pred_rot=None,pred_layer=None,verdict='pending',error_type=None,latency_s=None)
        records.append(dict(event=e,diagnostic_verdict=v,request_id=i))
    write_json(Path(out)/'api_pending.json',dict(design_id='D02',participant_id='MOCK_SERVER_ONLY',records=records))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--api',default='http://127.0.0.1:8001');p.add_argument('--mock',action='store_true');a=p.parse_args()
    if a.mock:a.output.mkdir(parents=True,exist_ok=False);mock_spool(a.output)
    r=upload_pending(a.output,a.api);print(f"READBACK OK: {len(r['records'])} events; all pending; session {r['session_id']}")
