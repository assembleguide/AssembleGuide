"""Local trial metrics. System decisions are not independent ground truth."""
import csv
import json
import time
import re
from pathlib import Path
from statistics import mean
from collections import Counter


def participant_id(value):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,40}',value):
        raise ValueError('Participant ID: 1-40 letters, digits, _ or - (no names).')
    return value


def write_json(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');tmp.replace(path)


class TrialLog:
    def __init__(self,out,design,participant,total,clock=time.monotonic):
        self.out=Path(out);self.design=design;self.participant=participant_id(participant);self.total=total;self.clock=clock
        self.start=None;self.end=None;self.requests={};self.events=[];self.steps=[];self.open_error={};self.episodes=[];self.last_step_time=0
        self.paused=False
    def begin(self):
        if self.start is not None:raise RuntimeError('Trial already started')
        self.start=self.clock();self.checkpoint('running')
    def elapsed(self):
        return None if self.start is None else max(0,(self.end if self.end is not None else self.clock())-self.start)
    def request(self,rid):
        if self.start is not None:self.requests[rid]=self.elapsed()
    def decision(self,result,accepted):
        if self.start is None:return
        t=self.elapsed();r=result['request_id'];step=result['step_before'];v=result['verdict'];request=self.requests.pop(r,None)
        is_error=v.startswith('WRONG_') or v=='MULTIPLE_ERRORS'
        if is_error and step not in self.open_error:
            episode={'step':step,'first_error_s':t,'corrected_s':None,'duration_s':None,'first_verdict':v}
            self.open_error[step]=episode;self.episodes.append(episode)
        if result['action']=='simulated_accept':
            self.steps.append({'step':step,'accepted_at_s':t,'step_elapsed_s':t-self.last_step_time});self.last_step_time=t
            if step in self.open_error:
                ep=self.open_error.pop(step);ep.update(corrected_s=t,duration_s=t-ep['first_error_s'])
        self.events.append({'request_id':r,'step':step,'decision_elapsed_s':t,'request_to_decision_s':None if request is None else t-request,'verdict':v,'errors':result.get('errors',''),'action':result['action'],'accepted_steps':accepted})
        self.checkpoint('running')
    def checkpoint(self,status,accepted=None):
        counts=Counter(e['verdict'] for e in self.events)
        delays=[e['request_to_decision_s'] for e in self.events if e['request_to_decision_s'] is not None]
        durations=[e['duration_s'] for e in self.episodes if e['duration_s'] is not None]
        n=len(self.steps) if accepted is None else accepted
        report={'design_id':self.design,'participant_id':self.participant,'mode':'ar','status':status,'elapsed_s':self.elapsed(),'accepted_steps':n,'total_steps':self.total,'all_steps_matched':status=='complete' and n==self.total,'assembly_verdict':'pending','paused_during_trial':self.paused,'eligible_for_formal_comparison':False,'system_error_episodes':len(self.episodes),'system_wrong_verdicts':0, 'unknown_verdicts':counts['UNKNOWN'],'mean_request_to_decision_s':mean(delays) if delays else None,'total_resolved_correction_s':sum(durations) if durations else None,'unresolved_error_episodes':len(self.open_error),'steps':self.steps,'error_episodes':self.episodes,'verdict_counts':dict(counts),'notes':['Elapsed is wall time from empty-board confirmation, includes any pauses.','One system error episode per step until acceptance; repeated warnings are not independent user mistakes. UNKNOWN is not an error.','Correction time is first detected wrong verdict to accepted step, not physical correction time.','Request-to-decision includes collection and inference, excludes time before the gate request.','System metrics are diagnostic; independent observer ground truth and comparable paper protocol required.']}
        report['system_wrong_verdicts']=sum(v for k,v in counts.items() if k.startswith('WRONG_') or k=='MULTIPLE_ERRORS')
        write_json(self.out/'experiment_result.json',report)
        fields=['request_id','step','decision_elapsed_s','request_to_decision_s','verdict','errors','action','accepted_steps']
        tmp=self.out/'experiment_events.csv.tmp'
        with tmp.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(self.events)
        tmp.replace(self.out/'experiment_events.csv')
        return report
    def finish(self,status,accepted):
        if self.end is None:self.end=self.clock()
        return self.checkpoint(status,accepted)


def show_result(report,out):
    """Modal result screen; no inference, no camera, and no invented ground truth."""
    import tkinter as tk
    from tkinter import ttk,filedialog
    import shutil
    root=tk.Tk();root.title('AssembleGuide | Session Result');root.geometry('710x650');root.configure(bg='#171e28')
    s=ttk.Style(root);s.theme_use('clam');s.configure('Result.TFrame',background='#171e28');s.configure('Result.TLabel',background='#171e28',foreground='#e9eef6')
    box=ttk.Frame(root,padding=24,style='Result.TFrame');box.pack(fill='both',expand=True)
    def label(text,size=12):ttk.Label(box,text=text,font=('Segoe UI',size),style='Result.TLabel',wraplength=650).pack(anchor='w',pady=5)
    def fmt(x):return '--' if x is None else f'{x:.2f} s'
    label('All steps matched' if report['all_steps_matched'] else 'Session stopped / incomplete',23)
    label('MOCK DATA — NOT A USER TRIAL' if report.get('mock') else 'Diagnostic result · independent final-board verification pending',11)
    label(f"{report['design_id']} | {report['participant_id']} | {report['accepted_steps']} / {report['total_steps']} steps",15)
    label(f"Assembly elapsed: {fmt(report['elapsed_s'])}    |    System error episodes: {report['system_error_episodes']}")
    label(f"Resolved correction: {fmt(report['total_resolved_correction_s'])}   |   UNKNOWN: {report['unknown_verdicts']}")
    label(f"Request → decision mean: {fmt(report['mean_request_to_decision_s'])}")
    label(f"Unresolved episodes: {report['unresolved_error_episodes']}   |   Pause: {'YES' if report['paused_during_trial'] else 'NO'}")
    tree=ttk.Treeview(box,columns=('step','elapsed','at'),show='headings',height=6)
    for k,t in [('step','Step'),('elapsed','Step time (s)'),('at','Accepted at (s)')]:tree.heading(k,text=t);tree.column(k,width=150,anchor='center')
    for row in report['steps']:tree.insert('', 'end',values=(row['step'],f"{row['step_elapsed_s']:.2f}",f"{row['accepted_at_s']:.2f}"))
    tree.pack(fill='x',pady=8)
    label('Saved: experiment_result.json / experiment_events.csv',10)
    def export():
        p=filedialog.asksaveasfilename(parent=root,defaultextension='.json',initialfile='experiment_result.json',filetypes=[('JSON','*.json')])
        if p and Path(p).resolve()!=(Path(out)/'experiment_result.json').resolve():shutil.copyfile(Path(out)/'experiment_result.json',p)
    buttons=ttk.Frame(box,style='Result.TFrame');buttons.pack(pady=10)
    ttk.Button(buttons,text='Export JSON',command=export).pack(side='left',padx=8)
    ttk.Button(buttons,text='Close',command=root.destroy).pack(side='left',padx=8)
    root.mainloop()


def self_test():
    from tempfile import TemporaryDirectory
    t=[100.];clock=lambda:t[0]
    with TemporaryDirectory() as d:
        log=TrialLog(d,'D02','TEST_01',2,clock);log.begin()
        def e(i,step,v,action,at,n):
            t[0]=100+at-.5;log.request(i);t[0]=100+at;log.decision(dict(request_id=i,step_before=step,verdict=v,action=action),n)
        e(1,1,'WRONG_POSITION','hold_and_retry',2,0);e(2,1,'WRONG_POSITION','hold_and_retry',3,0);e(3,1,'UNKNOWN','hold_and_retry',4,0);e(4,1,'NO_CHANGE','keep_reference_no_change',5,0);e(5,1,'CORRECT','simulated_accept',6,1);e(6,2,'CORRECT','simulated_accept',9,2)
        r=log.finish('complete',2);assert r['system_error_episodes']==1 and r['system_wrong_verdicts']==2 and r['unknown_verdicts']==1 and r['total_resolved_correction_s']==4 and r['mean_request_to_decision_s']==.5 and r['all_steps_matched'] and r['elapsed_s']==9 and r['assembly_verdict']=='pending' and not r['eligible_for_formal_comparison']
        assert len(list(csv.DictReader(open(Path(d)/'experiment_events.csv'))))==6
    print('EXPERIMENT LOG SELF TEST OK: duplicate warnings, UNKNOWN, correction, timing, local output')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--view',type=Path);p.add_argument('--mock-result',type=Path);a=p.parse_args()
    if a.self_test:self_test()
    elif a.mock_result:
        a.mock_result.mkdir(parents=True,exist_ok=False)
        t=[0.];log=TrialLog(a.mock_result,'D02','MOCK_UI_ONLY',6,lambda:t[0]);log.begin()
        n=0
        for i,(step,v,action,at) in enumerate([(1,'CORRECT','simulated_accept',5),(2,'WRONG_POSITION','hold_and_retry',9),(2,'CORRECT','simulated_accept',14),(3,'CORRECT','simulated_accept',20),(4,'CORRECT','simulated_accept',28),(5,'CORRECT','simulated_accept',35),(6,'CORRECT','simulated_accept',42)],1):
            t[0]=at-0.8;log.request(i);t[0]=at;n+=int(action=='simulated_accept');log.decision(dict(request_id=i,step_before=step,verdict=v,action=action),n)
        report=log.finish('complete',6);report['mock']=True;write_json(a.mock_result/'experiment_result.json',report);show_result(report,a.mock_result)
    elif a.view:show_result(json.loads(a.view.read_text(encoding='utf-8')),a.view.parent)
    else:p.error('Use --self-test or --view RESULT_JSON')
