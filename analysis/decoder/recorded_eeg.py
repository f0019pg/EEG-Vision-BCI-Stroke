"""Auditable same-day EEG replay. Originals are read-only.

Primary: correct mirror-pad crop, actual target/rest balanced accuracy, all
QC-evaluable trials, 0.1..6 s decision ends within observed task phases.
Legacy preprocessing is retained in a separately labelled sensitivity branch.
"""
from pathlib import Path
import os, sys, json, time, ast, hashlib, warnings, argparse, traceback
HERE=Path(__file__).resolve().parent
OUT=Path(os.environ.get('JNER_REPLAY_OUTPUT','replay_results')).resolve()
FAST_FILTER_SHA256=hashlib.sha256((HERE/'fast_filter.py').read_bytes()).hexdigest()
GAP_MAPPING_VERSION='segment-origin-250Hz-v1'
MANIFEST_PATH=None
from config import load_manifest, row_hash
THREADS=int(os.environ.get('TABLE3_THREADS','1'))
os.environ['OMP_NUM_THREADS']=str(THREADS)
os.environ['OPENBLAS_NUM_THREADS']=str(THREADS)
os.environ['MKL_NUM_THREADS']=str(THREADS)
os.environ['MNE_LOGGING_LEVEL']='ERROR'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
import mne, pyxdf, scipy, sklearn, pyriemann
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import importlib.metadata, joblib
from fast_filter import filter_notch_bandpass, VERSION as FAST_FILTER_VERSION
LEGACY=HERE/'model_components.py'
mne.set_log_level('ERROR')
warnings.filterwarnings('ignore',category=RuntimeWarning)
START=time.monotonic()

def log(stage,**kw):
    print(json.dumps({'elapsed_s':round(time.monotonic()-START,1),'stage':stage,**kw},ensure_ascii=True),flush=True)

def clean(x):
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,(np.integer,)): return int(x)
    if isinstance(x,(np.bool_,)): return bool(x)
    if isinstance(x,(float,np.floating)): return float(x) if np.isfinite(x) else None
    return x

def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(clean(data),ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(tmp,path)

def namespace():
    import model_components
    return vars(model_components)

def load_raw(path,return_timing=False):
    streams,_=pyxdf.load_xdf(str(path),select_streams=[{'name':'EGI NetAmp 0'},{'name':'Current_state'}],dejitter_timestamps=False,verbose=False)
    eeg=next(s for s in streams if s['info']['name'][0]=='EGI NetAmp 0')
    marker=next(s for s in streams if s['info']['name'][0]=='Current_state')
    data=np.nan_to_num(np.asarray(eeg['time_series']).T)
    sf=float(eeg['info']['nominal_srate'][0]); n=data.shape[1]
    info=mne.create_info([f'E{i+1}' for i in range(data.shape[0])]+['stim ch'],sf,['eeg']*data.shape[0]+['stim'])
    raw=mne.io.RawArray(np.vstack([data,np.zeros((1,n))]),info,verbose=False)
    idx=np.round((marker['time_stamps']-eeg['time_stamps'][0])*sf).astype(int)
    good=(idx>=0)&(idx<n); labs=np.asarray(marker['time_series']).reshape(-1)[good].astype(int)
    events=np.column_stack([idx[good],np.zeros(good.sum(),dtype=int),labs+1])
    events=events[np.argsort(events[:,0])]
    raw.add_events(events,stim_channel='stim ch',replace=True)
    if return_timing:
        timing={'eeg_timestamps':np.asarray(eeg['time_stamps'],dtype=float),
                'marker_timestamps':np.asarray(marker['time_stamps'],dtype=float),
                'marker_raw_labels':np.asarray(marker['time_series']).reshape(-1).astype(int)}
        return raw,int(round(sf)),timing
    return raw,int(round(sf))

def _file_sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def implementation_hashes():
    return {name:_file_sha256(HERE/name) for name in
            ('recorded_eeg.py','model_components.py','fast_filter.py','config.py')}


def rest_integrity_mask(specs,rests,overrides):
    """Apply reviewed segment ends before estimating robust Rest QC thresholds."""
    keep=np.ones(len(specs),dtype=bool)
    for override in overrides:
        marker=int(override['marker_sample']);limit=int(override['end_exclusive'])
        matching=[x['rest'] for x in rests if x['marker_sample']==marker]
        assert len(matching)==1, 'Reviewed Rest marker not found exactly once'
        rejected=np.array([x['group']==matching[0] and x['end']>limit for x in specs])
        if 'expected_excluded_windows' in override:
            assert int(rejected.sum())==int(override['expected_excluded_windows'])
        keep &= ~rejected
    return keep

def gap_calibration_specs(row,sf,timing,legacy_specs):
    """Correct only manifest-declared TRAIN discontinuities; no time interpolation.

    Nominal250Hz within each continuous segment uses that segment's first EEG
    timestamp as origin. It is NOT per-marker nearest-sample mapping. The latter
    is recorded only as an independent timing diagnostic. A full inclusive0–4s
    calibration epoch must fit inside one segment, preserving the old contract.
    """
    expected_gaps=row.get('train_gap_indices',[])
    if not expected_gaps:
        return legacy_specs,{'applied':False,'version':GAP_MAPPING_VERSION,
                             'reason':'No verified persistent TRAIN discontinuity; original indexing and calibration retained.'}
    assert sf==250
    ts=timing['eeg_timestamps']; mts=timing['marker_timestamps']; labels=timing['marker_raw_labels']
    gaps=np.flatnonzero(np.diff(ts)>5.)+1
    assert gaps.tolist()==expected_gaps,'TRAIN gaps differ from the explicit reviewed manifest'
    limits=[0]+gaps.tolist()+[len(ts)]
    segments=[]
    for j,(left,right) in enumerate(zip(limits[:-1],limits[1:])):
        segments.append({'segment':j,'start_index':left,'end_exclusive':right,
                         'first_timestamp_from_file_start_s':float(ts[left]-ts[0]),
                         'last_timestamp_from_file_start_s':float(ts[right-1]-ts[0]),
                         'endpoint_drift_actual_minus_nominal_s':float(ts[right-1]-ts[left]-(right-left-1)/sf)})
    records=[]; accepted=[]; occupied=set()
    for marker_row in np.argsort(mts,kind='stable'):
        raw_label=int(labels[marker_row])
        if raw_label not in (0,1,2): continue
        mt=float(mts[marker_row]); code=raw_label+1
        old=int(np.round((mt-ts[0])*sf))
        rec={'raw_marker_row':int(marker_row),'raw_label':raw_label,'processed_class':code,
             'time_from_eeg_start_s':float(mt-ts[0]),'legacy_nominal_index':old,
             'corrected_index':None,'segment':None,'accepted':False,'reason':None}
        segment=next((s for s in segments if ts[s['start_index']]<=mt<=ts[s['end_exclusive']-1]),None)
        if segment is None:
            rec['reason']='marker_inside_recording_gap' if ts[0]<=mt<=ts[-1] else 'marker_outside_recorded_eeg'
        else:
            left=segment['start_index']; right=segment['end_exclusive']
            sample=left+int(np.round((mt-ts[left])*sf))
            near=left+int(np.argmin(np.abs(ts[left:right]-mt)))
            rec.update(corrected_index=sample,segment=segment['segment'],
                       nearest_sample_index=near,segment_origin_minus_nearest_s=(sample-near)/sf)
            if left<=sample<right:
                rec['mapped_sample_timestamp_minus_marker_s']=float(ts[sample]-mt)
            if sample<left or sample+4*sf>=right:
                rec['reason']='full_0_to_4s_epoch_exceeds_continuous_segment'
            elif sample==0:
                rec['reason']='initial_event_not_detected_under_legacy_semantics'
            elif sample in occupied:
                rec['reason']='repeated_marker_sample_dropped'
            else:
                rec['accepted']=True; occupied.add(sample); accepted.append(rec)
        records.append(rec)
    accepted.sort(key=lambda x:x['corrected_index'])
    specs=[]
    for group,rec in enumerate(accepted):
        for k in range(31):
            start=rec['corrected_index']+round(k*sf/10)
            specs.append({'start':start,'end':start+sf,'label':rec['processed_class'],
                          'group':group,'end_rel':1+k/10})
    legacy_counts={str(c):len({s['group'] for s in legacy_specs if s['label']==c}) for c in (1,2,3)}
    corrected_counts={str(c):sum(r['processed_class']==c for r in accepted) for c in (1,2,3)}
    if row.get('expected_train_class_epochs'):
        assert corrected_counts==row['expected_train_class_epochs'],'Corrected cue counts differ from reviewed manifest'
    source=Path(row['train_path']); before=source.stat(); source_hash=_file_sha256(source); after=source.stat()
    assert before.st_size==after.st_size and before.st_mtime_ns==after.st_mtime_ns,'TRAIN source changed during audit'
    audit={'applied':True,'version':GAP_MAPPING_VERSION,'source_path':str(source),
           'source_sha256':source_hash,'source_bytes':after.st_size,'source_mtime_ns':after.st_mtime_ns,
           'worker_sha256':_file_sha256(Path(__file__)),'manifest_row_sha256':row_hash(row),
           'mapping_method':'Within each continuous segment: segment_start_index + round((marker_timestamp - first_segment_EEG_timestamp)*250). Nearest-sample mapping is diagnostic only.',
           'full_epoch_requirement':'Inclusive0–4s epoch must fit in one segment: marker_index+1000 < segment_end_exclusive. Each accepted epoch supplies31 one-second windows, step0.1s.',
           'scope':'Corrected-padding calibration only. Legacy calibration, rehabilitation indexing, QC thresholds and sessions without declared discontinuities are unchanged.',
           'segments':segments,'gap_first_post_sample_indices':gaps.tolist(),'markers':records,
           'summary':{'legacy_epochs':sum(legacy_counts.values()),'legacy_windows':len(legacy_specs),
                      'corrected_epochs':len(accepted),'corrected_windows':len(specs),
                      'legacy_class_epoch_counts':legacy_counts,'corrected_class_epoch_counts':corrected_counts,
                      'restored_postgap_cues':sum(r['segment']>0 for r in accepted),
                      'excluded_cues':sum(not r['accepted'] for r in records),
                      'excluded_in_gap_cues':sum(r['reason']=='marker_inside_recording_gap' for r in records),
                      'excluded_full_epoch_cues':sum(r['reason']=='full_0_to_4s_epoch_exceeds_continuous_segment' for r in records)}}
    return specs,audit

def pp_dual(win,sf):
    # Preserve historical FIR settings, CAR and resampling. Correct only crop.
    pad_n=2*sf; actual=min(pad_n,win.shape[1])
    x=np.concatenate([win[:,:actual][:,::-1],win,win[:,-actual:][:,::-1]],axis=1)
    x=mne.filter.notch_filter(x,Fs=sf,freqs=(60.,120.),verbose=False)
    x=mne.filter.filter_data(x,sfreq=sf,l_freq=4,h_freq=35,method='fir',verbose=False)
    x=x-x.mean(axis=0,keepdims=True)
    paired=np.stack([x[:,pad_n:pad_n+win.shape[1]],x[:,actual:actual+win.shape[1]]])
    if sf!=128: paired=mne.filter.resample(paired,down=sf/128.,npad='auto',axis=2)
    return paired

def prepare_windows(specs,raw,sf,ns):
    """Store covariances + QC features, not large repeated signal arrays."""
    n=len(specs); cov=np.empty((2,n,128,128)); features=np.empty((2,n,3))
    equivalence={'reference':'scalar MNE pp_dual', 'checked_windows':0,
                 'check_scope':'first and last window of every batch, both crop branches',
                 'relative_l2_tolerance':1e-10,'signal_relative_l2_max':0.,
                 'oas_relative_l2_max':0.,'signal_max_abs_difference':0.,
                 'oas_max_abs_difference':0.}
    data=raw.get_data(picks=np.arange(128))
    for base in range(0,n,40):
        batch=specs[base:base+40]
        w=np.stack([data[:,s['start']:s['end']] for s in batch])
        assert w.shape[1:]==(128,sf)
        actual=min(2*sf,w.shape[2])
        x=np.concatenate([w[:,:,:actual][:,:,::-1],w,w[:,:,-actual:][:,:,::-1]],axis=2)
        x=filter_notch_bandpass(x,sfreq=sf)
        x=x-x.mean(axis=1,keepdims=True)
        pp=np.stack([x[:,:,2*sf:3*sf],x[:,:,actual:actual+sf]])
        if sf!=128: pp=mne.filter.resample(pp,down=sf/128.,npad='auto',axis=3)
        cov[:,base:base+len(batch)]=Covariances('oas').transform(pp.reshape(-1,128,128)).reshape(2,len(batch),128,128)
        for k in sorted({0,len(batch)-1}):
            ref=pp_dual(w[k],sf)
            ref_cov=Covariances('oas').transform(ref)
            equivalence['checked_windows']+=1
            for b in (0,1):
                delta=ref[b]-pp[b,k]
                rel=float(np.linalg.norm(delta)/max(np.linalg.norm(ref[b]),np.finfo(float).tiny))
                cdelta=ref_cov[b]-cov[b,base+k]
                crel=float(np.linalg.norm(cdelta)/max(np.linalg.norm(ref_cov[b]),np.finfo(float).tiny))
                equivalence['signal_relative_l2_max']=max(equivalence['signal_relative_l2_max'],rel)
                equivalence['oas_relative_l2_max']=max(equivalence['oas_relative_l2_max'],crel)
                equivalence['signal_max_abs_difference']=max(equivalence['signal_max_abs_difference'],float(np.max(np.abs(delta))))
                equivalence['oas_max_abs_difference']=max(equivalence['oas_max_abs_difference'],float(np.max(np.abs(cdelta))))
                assert rel<1e-10 and crel<1e-10, f'Fast FIR equivalence failed: window={base+k}, branch={b}, signal={rel}, OAS={crel}'
        for b in range(2):
            for j in range(len(batch)):
                f=ns['_qc_feats_one_window'](pp[b,j],128)
                features[b,base+j]=[f['ptp_max'],f['flat_frac'],f['hf_ratio']]
        if (base+len(batch))%400==0 or base+len(batch)==n: log('windows',completed=base+len(batch),total=n)
    return cov,features,equivalence

def window_qc(features,selected):
    keep=np.zeros(len(features),dtype=bool)
    if not np.any(selected): return keep
    f=features[selected]; p=f[:,0]
    z=.6745*(p-np.median(p))/(np.median(np.abs(p-np.median(p)))+1e-12)
    keep[selected]=~((z>6)|(f[:,1]>.20)|(f[:,2]>2.5))
    return keep

def trial_qc(features,selected,groups,mode):
    keep=window_qc(features,selected)
    for g in np.unique(groups[selected]):
        ix=selected&(groups==g); good=int(keep[ix].sum()); total=int(ix.sum())
        reject=(good<3 or good<int(.2*total)) if mode=='train' else (good<=int(.4*total))
        if reject: keep[ix]=False
    return keep

def train_specs(raw,sf):
    ev=mne.find_events(raw,shortest_event=1,verbose=False)
    epochs=mne.Epochs(raw,ev,event_id={'grasp':1,'release':2,'rest':3},tmin=0,tmax=4,picks=np.arange(128),baseline=None,preload=False,verbose=False,event_repeated='drop')
    epochs.drop_bad()
    rows=[]
    for group,e in enumerate(epochs.events):
        for k in range(31):
            s=int(e[0])+round(k*sf/10)
            rows.append({'start':s,'end':s+sf,'label':int(e[2]),'group':group,'end_rel':1+k/10})
    return rows

def rehab_specs(raw,sf):
    ev=mne.find_events(raw,shortest_event=1,verbose=False)
    active=[]; rest=[]; trials=[]; rests=[]
    for i,(sample,_,code) in enumerate(ev):
        sample=int(sample); code=int(code)
        if code in (1,2):
            expected=11 if code==1 else 3
            stop=None; reason='no_terminal_marker'; terminal=None
            for nxt,_,nc in ev[i+1:]:
                if int(nc)==expected: stop=int(nxt); terminal=int(nc); reason=None; break
                if int(nc) in (1,2,3,5,11): reason='contradictory_boundary_'+str(int(nc)); break
            tid=len(trials)
            tr={'trial':tid,'target':code,'marker_sample':sample,'stop_sample':stop,'terminal_code':terminal,'reason':reason,'span_s':(stop-sample)/sf if stop else None}
            trials.append(tr)
            if stop is None: continue
            for k in range(100):
                s=max(0,sample-sf)+round(k*sf/10); end=s+sf
                if end>stop or end>raw.n_times: continue
                active.append({'start':s,'end':end,'label':code,'group':tid,'end_rel':(end-sample)/sf})
        elif code==3:
            # Legacy six-second windows retained for provenance; mark windows
            # that cross the first subsequent active/trial boundary ineligible.
            stop=min(sample+6*sf,raw.n_times)
            bound=raw.n_times
            for nxt,_,nc in ev[i+1:]:
                if int(nc) in (1,2,3,5,11): bound=int(nxt); break
            rid=len(rests); rests.append({'rest':rid,'marker_sample':sample,'boundary_sample':bound,'nominal_stop':stop})
            for k in range(51):
                s=sample+round(k*sf/10); end=s+sf
                if end>stop: continue
                rest.append({'start':s,'end':end,'label':3,'group':rid,'end_rel':(end-sample)/sf,'within_boundary':end<=bound})
    return active,rest,trials,rests

def threshold_rows(pred,keep,groups,ends,trials,target):
    rows=[]
    for tr in trials:
        if tr['target']!=target: continue
        ix=np.where(keep&(groups==tr['trial']))[0]
        ix=ix[np.argsort(ends[ix])]
        hits=ix[pred[ix]==target]
        success=len(hits)>=5
        rows.append({**tr,'evaluable':bool(len(ix)),'n_windows':len(ix),'n_target_predictions':len(hits),
                     'success':success if len(ix) else None,'latency_s':float(ends[hits[4]]) if success else None})
    return rows

def metrics(pred,rpred,keep,rkeep,labels,groups,ends,trials,target):
    mask=keep&(labels==target)
    rows=threshold_rows(pred,keep,groups,ends,trials,target)
    evaluated=[r for r in rows if r['evaluable']]
    hits=[r for r in evaluated if r['success']]
    recall=float(np.mean(pred[mask]==target)) if mask.any() else np.nan
    spec=float(np.mean(rpred[rkeep]==3)) if rkeep.any() else np.nan
    return {'balanced_accuracy_pct':50*(recall+spec),'recall_pct':100*recall,'specificity_pct':100*spec,
            'success_pct':100*len(hits)/len(evaluated) if evaluated else np.nan,
            'latency_s':float(np.mean([r['latency_s'] for r in hits])) if hits else np.nan,
            'target_windows':int(mask.sum()),'rest_windows':int(rkeep.sum()),'trials_total':len(rows),
            'trials_evaluable':len(evaluated),'trials_successful':len(hits),'trials_not_evaluable':len(rows)-len(evaluated),'trials':rows}

def run(row):
    pid=row['patient']; day=int(row['day']); tag=f'{pid}_{day}'
    folder=OUT/'sessions'; path=folder/(tag+'.json')
    if path.exists():
        prior=json.loads(path.read_text(encoding='utf-8'))
        assert prior['script_sha256']==_file_sha256(__file__), 'Existing result uses a different implementation; use a fresh output directory'
        assert prior['implementation_sha256']==implementation_hashes(), 'Shared implementation changed; use a fresh output directory'
        assert prior['manifest_row_sha256']==row_hash(row), 'Manifest row changed; use a fresh output directory'
        for k in ('train_path','rehab_path'):
            assert prior['source_files'][k]['sha256']==_file_sha256(row[k]), 'Raw input changed'
        log('already_complete',session=tag); return
    ns=namespace(); sources={k:row[k] for k in ('train_path','rehab_path')}
    result={'patient':pid,'day':day,'source_files':{k:{'path':v,'bytes':Path(v).stat().st_size,'mtime_ns':Path(v).stat().st_mtime_ns,'sha256':_file_sha256(v)} for k,v in sources.items()},
            'environment':{n:importlib.metadata.version(n) for n in ['numpy','scipy','mne','pyxdf','pyriemann','scikit-learn']},
            'python':sys.version,'blas_threads':THREADS,'manifest_sha256':_file_sha256(MANIFEST_PATH),'legacy_source_sha256':hashlib.sha256(LEGACY.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'branches':{},'manifest_row_sha256':row_hash(row),'stored':row.get('stored',{})}
    result['fast_filter_sha256']=FAST_FILTER_SHA256
    result['implementation_sha256']=implementation_hashes()
    for name,expected in row.get('source_sha256',{}).items():
        assert result['source_files'][name]['sha256']==expected, 'Input checksum differs from reviewed manifest'
    result['filter_implementation']={'version':FAST_FILTER_VERSION,
                                    'method':'MNE-designed FIR, full linear FFT convolution, reflect_limited padding, zero phase',
                                    'reference_check':'first and last window of every batch; relative signal and OAS tolerance 1e-10'}
    result['filter_equivalence']={}
    log('load_calibration',session=tag)
    affected=bool(row.get('train_gap_indices',[]))
    if affected:
        raw,sf,timing=load_raw(row['train_path'],return_timing=True)
    else:
        raw,sf=load_raw(row['train_path']); timing=None
    assert sf==250
    ts=train_specs(raw,sf); log('calibration_preprocess',session=tag,windows=len(ts))
    corrected_ts,mapping=gap_calibration_specs(row,sf,timing,ts)
    result['calibration_mapping']=mapping
    if affected: save(OUT/'calibration_mapping'/(tag+'.json'),mapping)
    C,F,eq=prepare_windows(ts,raw,sf,ns); result['filter_equivalence']['calibration']=eq
    models={}; trainmeta={}
    for b in (0,1):
        if b==1 and affected:
            del C,F
            ts=corrected_ts
            log('corrected_gap_calibration_preprocess',session=tag,windows=len(ts),summary=mapping['summary'])
            C,F,eq=prepare_windows(ts,raw,sf,ns)
            result['filter_equivalence']['corrected_gap_calibration']=eq
        labs=np.array([s['label'] for s in ts]); groups=np.array([s['group'] for s in ts])
        for target in (1,2):
            selected=np.isin(labs,[target,3]); keep=trial_qc(F[b],selected,groups,'train')
            assert set(labs[keep])=={target,3},'Empty calibration class'
            model=Pipeline([('ts',TangentSpace(metric='riemann')),('scaler',StandardScaler()),('lr',LogisticRegression(max_iter=1000))])
            log('fit',session=tag,padding=b,target=target,windows=int(keep.sum()))
            model.fit(C[b,keep],labs[keep]); models[b,target]=model
            trainmeta[f'{b}_{target}']={'before':int(selected.sum()),'after':int(keep.sum()),'class_counts':{str(k):int(np.sum(labs[keep]==k)) for k in (target,3)},'iterations':model.named_steps['lr'].n_iter_.tolist()}
    result['training']=trainmeta
    del C,F,ts,raw,timing,corrected_ts
    (OUT/'models').mkdir(parents=True,exist_ok=True)
    joblib.dump(models,OUT/'models'/(tag+'.joblib'),compress=3)
    log('load_rehab',session=tag)
    if row.get('rest_segment_end_overrides'):
        raw,sf,rehab_timing=load_raw(row['rehab_path'],return_timing=True)
        timestamps=rehab_timing['eeg_timestamps']
        for override in row['rest_segment_end_overrides']:
            boundary=int(override['end_exclusive'])
            assert 0<boundary<len(timestamps) and timestamps[boundary]-timestamps[boundary-1]>5., 'Reviewed Rest discontinuity is absent'
        del rehab_timing,timestamps
    else:
        raw,sf=load_raw(row['rehab_path'])
    a,r,trials,rests=rehab_specs(raw,sf)
    log('rehab_preprocess',session=tag,active_windows=len(a),rest_windows=len(r))
    C,F,eq=prepare_windows(a+r,raw,sf,ns); result['filter_equivalence']['rehabilitation']=eq; del raw
    n=len(a); ac,rc=C[:,:n],C[:,n:]; af,rf=F[:,:n],F[:,n:]
    labels=np.array([s['label'] for s in a]); groups=np.array([s['group'] for s in a]); ends=np.array([s['end_rel'] for s in a])
    restbound=np.array([s['within_boundary'] for s in r],dtype=bool)
    rest_integrity=rest_integrity_mask(r,rests,row.get('rest_segment_end_overrides',[]))
    rest_eligible=restbound & rest_integrity
    result['integrity_qc']={'rest_overrides':row.get('rest_segment_end_overrides',[]),
                          'excluded_window_count':int((restbound & ~rest_integrity).sum()),
                          'method':'Boundary and approved integrity masks precede Rest median/MAD QC.'}
    result['counts']={'active_windows_before_qc':n,'rest_windows_before_qc':len(r),'rest_windows_crossing_boundary':int((~restbound).sum()),'trials':trials,'rest_segments':rests}
    npz={'label':labels,'trial':groups,'end_s':ends,'active_qc_features':af,'rest_qc_features':rf,'rest_within_boundary':restbound,'rest_integrity_mask':rest_integrity}
    for b in (0,1):
        for target in (1,2):
            log('predict',session=tag,padding=b,target=target)
            model=models[b,target]
            pred=model.predict(ac[b]); rpred=model.predict(rc[b])
            npz[f'pred_{b}_{target}']=pred; npz[f'rest_pred_{b}_{target}']=rpred
            rk=window_qc(rf[b],rest_eligible)
            for name,sel in [('six_seconds', (ends>1e-8)&(ends<=6+1e-8)),('zero_inclusive',(ends>=-1e-8)&(ends<=6+1e-8)),('post_marker_only',(ends>=1-1e-8)&(ends<=6+1e-8)),('uncapped',np.ones(n,dtype=bool))]:
                keep=trial_qc(af[b],sel,groups,'rt')
                label=('legacy_padding' if b==0 else 'corrected_padding')+'_'+name
                result['branches'].setdefault(label,{})[str(target)]=metrics(pred,rpred,keep,rk,labels,groups,ends,trials,target)
            if b==0:
                # Recreate old grasp-only extraction, QC and threshold-selected
                # target denominator; release bug used grasp predictions as TPR.
                oldkeep=trial_qc(af[b],labels==1,groups,'rt')
                oldrk=window_qc(rf[b],np.ones(len(r),dtype=bool))
                if target==1:
                    oldtr=threshold_rows(pred,oldkeep,groups,ends,trials,1)
                    successful={x['trial'] for x in oldtr if x['success']}
                    oldkeep=oldkeep&np.isin(groups,list(successful))
                frac=float(np.mean(pred[oldkeep]==target)) if oldkeep.any() else np.nan
                restfpr=float(np.mean(rpred[oldrk]==target)) if oldrk.any() else np.nan
                result.setdefault('legacy_reconstruction',{})[str(target)]={'incorrect_release_proxy_or_grasp_recall':frac,'rest_fpr':restfpr,'balanced_accuracy_pct':50*(frac+1-restfpr),'windows_before':int(np.sum(labels==1)),'windows_after':int(oldkeep.sum()),'rest_before':len(r),'rest_after':int(oldrk.sum())}
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/(tag+'_predictions.npz'),**npz)
    result['elapsed_s']=time.monotonic()-START
    save(path,result)
    log('complete',session=tag,primary={k:{f:v[f] for f in ['balanced_accuracy_pct','success_pct','latency_s','trials_evaluable']} for k,v in result['branches']['corrected_padding_six_seconds'].items()})

def main():
    global OUT, MANIFEST_PATH
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',required=True); ap.add_argument('--data-root',required=True)
    ap.add_argument('--output',required=True); ap.add_argument('--index',type=int)
    args=ap.parse_args(); OUT=Path(args.output).resolve(); MANIFEST_PATH=Path(args.manifest).resolve()
    rows=load_manifest(MANIFEST_PATH,args.data_root)
    if args.index is not None: rows=[rows[args.index]]
    failures=[]
    with threadpool_limits(limits=THREADS):
        for row in rows:
            try: run(row)
            except Exception as e:
                failures.append({'participant_id':row['patient'],'session_id':row['day'],'error':repr(e),'traceback':traceback.format_exc()})
                log('error',**failures[-1]); save(OUT/'errors.json',failures)
    return 1 if failures else 0

if __name__=='__main__': sys.exit(main())
