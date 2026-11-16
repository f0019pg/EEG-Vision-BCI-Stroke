"""Six-model trial-grouped CV. Source data/manuscript are read-only.

Primary corrected-crop and paired legacy-crop diagnostic use identical trials,
training-only QC thresholds, folds, model settings and EEGNet seeds.
"""
from pathlib import Path
import os,sys,json,time,hashlib,ast,argparse,warnings,traceback
HERE=Path(__file__).resolve().parent
OUT=Path('benchmark_results').resolve()
MANIFEST_PATH=None
DATA_ROOT=None
from config import load_manifest
THREADS=int(os.environ.get('TABLE2_THREADS','2'))
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]=str(THREADS)
os.environ['MNE_LOGGING_LEVEL']='ERROR'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
import scipy,sklearn,mne,pyriemann,pyxdf
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,balanced_accuracy_score
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from threadpoolctl import threadpool_limits
import recorded_eeg as ref
from fast_filter import filter_notch_bandpass
mne.set_log_level('ERROR')
START=time.monotonic()
CFG={
 'version':'portable-1.0.0',
 'fs_acquired':250,'fs_processed':128,'window_s':1,'starts_s':[round(k/10,1) for k in range(31)],
 'padding':'historical mirrored ends capped at one window; corrected crop keeps actual central original samples',
 'filters':'historical MNE FIR notch60/120 then FIR4-35Hz; CAR; resample128Hz',
 'gaps':'segment-origin correction only for discontinuities explicitly reviewed in manifest',
 'folds':5,'splitter':'StratifiedGroupKFold(shuffle=True, random_state=42) before QC; original cue trial grouped',
 'qc':'ptp robust z>6, flat fraction>.20, HF ratio>2.5; median/MAD fitted using training windows ONLY; per-trial reject fewer than3 or20% windows; same masks all models and both crop branches',
 'ts':'OAS; TangentSpace(metric=riemann); StandardScaler; LR(max_iter=1000), SVC(default RBF), LDA(default svd); all learned stages train-only',
 'fbcsp':'historical Butterworth order4 banks4-8/8-13/13-35Hz;2 CSP components per band, Ledoit-Wolf; LDA or default RBF SVC',
 'eegnet':'original local EEGNet class, Adam lr0.001,30epochs,batch64,dropout.25; fixed train seeds42+fold; eval() for test; no test-set adaptation or model selection',
 'epochs':30,'batch_size':64,'seed':42,
 'branches':['corrected','legacy_crop_matched'],
 'primary_metric':'unweighted mean of5 held-out fold window accuracies per session; mean/sampleSD across included sessions',
 'inference':'mean sessions within each participant; Friedman per task, paired64 sign-flips TS+LR versus5 alternatives; Holm jointly across10',
 'not_changed':'raw recordings, stored workbook, Google Doc, original source code; no hyperparameter search or favorable-result selection',
 'historical_limit':'original workbook lacks producing-code hash/fold predictions/EEGNet epoch+seed log; new legacy-crop branch is a matched diagnostic, NOT an exact replay of original historical execution'
}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
CONF_HASH=hashlib.sha256(json.dumps(CFG,sort_keys=True).encode()).hexdigest()
def clean(x):
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [clean(v) for v in x]
 if isinstance(x,np.ndarray):return clean(x.tolist())
 if isinstance(x,np.generic):return x.item()
 return x
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
 tmp.write_text(json.dumps(clean(x),ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,p)
def log(stage,**kw):print(json.dumps({'elapsed_s':round(time.monotonic()-START,1),'stage':stage,**clean(kw)}),flush=True)
def manifest(): return load_manifest(MANIFEST_PATH,DATA_ROOT)
def key(r):return f"{r['patient']}_{r['day']}"
def namespace():return ref.namespace()
def make_folds(labels,groups,feat,target):
 inds=np.flatnonzero(np.isin(labels,[target,3])); folds=[]
 cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
 for f,(tri,tei) in enumerate(cv.split(np.zeros(len(inds)),labels[inds],groups[inds])):
  train,test=inds[tri],inds[tei]
  assert not set(groups[train])&set(groups[test])
  med=float(np.median(feat[train,0]));mad=float(np.median(np.abs(feat[train,0]-med)))
  z=.6745*(feat[:,0]-med)/(mad+1e-12)
  good=~((z>6)|(feat[:,1]>.20)|(feat[:,2]>2.5))
  keep=[]
  for arr in [train,test]:
   mask=good[arr].copy()
   for g in np.unique(groups[arr]):
    sel=groups[arr]==g;n=int(mask[sel].sum());total=int(sel.sum())
    if n<3 or n<int(.2*total):mask[sel]=False
   keep.append(arr[mask])
  tr,te=keep
  assert len(np.unique(labels[tr]))==2 and len(np.unique(labels[te]))==2
  assert not set(groups[tr])&set(groups[te])
  folds.append({'fold':f,'train':tr.tolist(),'test':te.tolist(),'qc_training_ptp_median':med,'qc_training_ptp_mad':mad,
   'n_train_before':len(train),'n_test_before':len(test),'n_train':len(tr),'n_test':len(te),
   'train_groups':np.unique(groups[tr]).tolist(),'test_groups':np.unique(groups[te]).tolist(),
   'n_train_by_label':{str(c):int((labels[tr]==c).sum()) for c in [target,3]},'n_test_by_label':{str(c):int((labels[te]==c).sum()) for c in [target,3]}})
 return folds
def prepare(row):
 tag=key(row);folder=OUT/'cache'/tag;done=folder/'prepared.json'
 if done.exists():
  d=json.loads(done.read_text());assert d['config_sha256']==CONF_HASH;assert d['source_sha256']==sha(row['train_path']);log('prep_resume',session=tag);return
 folder.mkdir(parents=True,exist_ok=True)
 st=Path(row['train_path']).stat();sourcehash=sha(row['train_path'])
 if row.get('source_sha256',{}).get('train_path'):
  assert sourcehash==row['source_sha256']['train_path'],'Calibration checksum differs from reviewed manifest'
 raw,sf,timing=ref.load_raw(row['train_path'],return_timing=True)
 old=ref.train_specs(raw,sf);specs,gapaudit=ref.gap_calibration_specs(row,sf,timing,old)
 n=len(specs);assert sf==250
 X=np.lib.format.open_memmap(folder/'X_corrected.npy',mode='w+',dtype='float64',shape=(n,128,128))
 L=np.lib.format.open_memmap(folder/'X_legacy_crop_matched.npy',mode='w+',dtype='float64',shape=(n,128,128))
 feat=np.zeros((n,3));data=raw.get_data(picks=np.arange(128));ns=namespace();maxerr=0.;checked=0
 for b in range(0,n,40):
  sp=specs[b:b+40];w=np.stack([data[:,s['start']:s['end']] for s in sp]);actual=min(2*sf,w.shape[-1])
  pad=np.concatenate([w[:,:,:actual][:,:,::-1],w,w[:,:,-actual:][:,:,::-1]],axis=2)
  fil=filter_notch_bandpass(pad,sfreq=sf);fil-=fil.mean(axis=1,keepdims=True)
  pair=np.stack([fil[:,:,2*sf:3*sf],fil[:,:,actual:actual+sf]])
  pair=mne.filter.resample(pair,down=sf/128.,npad='auto',axis=3)
  for j in sorted({0,len(sp)-1}):
   scalar=ref.pp_dual(w[j],sf);error=np.linalg.norm(pair[:,j]-scalar)/max(np.linalg.norm(scalar),np.finfo(float).tiny)
   maxerr=max(maxerr,float(error));checked+=1;assert error<1e-10
  L[b:b+len(sp)]=pair[0];X[b:b+len(sp)]=pair[1]
  for j in range(len(sp)):
   f=ns['_qc_feats_one_window'](pair[1,j],128);feat[b+j]=[f['ptp_max'],f['flat_frac'],f['hf_ratio']]
 X.flush();L.flush();assert np.isfinite(X).all() and np.isfinite(L).all()
 labels=np.array([s['label'] for s in specs]);groups=np.array([s['group'] for s in specs]);starts=np.array([s['start'] for s in specs])
 np.savez(folder/'metadata.npz',labels=labels,groups=groups,starts=starts,features=feat)
 folds={task:make_folds(labels,groups,feat,t) for task,t in [('grasp',1),('release',2)]}
 save(folder/'folds.json',folds)
 after=Path(row['train_path']).stat();assert (st.st_size,st.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
 save(done,{'config_sha256':CONF_HASH,'patient':row['patient'],'day':int(row['day']),'source':row['train_path'],'source_sha256':sourcehash,
 'source_bytes':st.st_size,'source_mtime_ns':st.st_mtime_ns,'n_windows':n,'n_groups':len(np.unique(groups)),
 'gap_audit':gapaudit,'scalar_reference_checked':checked,'max_relative_error':maxerr,
 'x_shape':list(X.shape),'x_dtype':str(X.dtype),'folds_sha256':sha(folder/'folds.json'),'metadata_sha256':sha(folder/'metadata.npz'),
 'implementation_sha256':sha(__file__),'legacy_source_sha256':sha(ref.LEGACY)})
 log('prepared',session=tag,n=n,max_relative_error=maxerr)
def record_fold(rows,preds,model,task,branch,fold,ytrue,ypred,indices,extra=None):
 predarr=np.asarray(ypred)
 rows.append({'model':model,'task':task,'branch':branch,'fold':fold,'accuracy':float(accuracy_score(ytrue,predarr)),
 'balanced_accuracy':float(balanced_accuracy_score(ytrue,predarr)),'n_test':len(ytrue),**(extra or {})})
 preds[f'{branch}__{task}__{model}__f{fold}']=np.column_stack([indices,ytrue,predarr]).astype(np.int64)
def ml(row,branches=None):
 tag=key(row);folder=OUT/'cache'/tag;dest=OUT/'ml'/tag;done=dest.with_suffix('.json')
 if done.exists():
  assert json.loads(done.read_text())['config_sha256']==CONF_HASH;log('ml_resume',session=tag);return
 prep=json.loads((folder/'prepared.json').read_text());assert prep['config_sha256']==CONF_HASH
 metadata=np.load(folder/'metadata.npz');labels=metadata['labels'];groups=metadata['groups'];folds=json.loads((folder/'folds.json').read_text())
 rows=[];preds={};warns=[];ns=namespace()
 for branch in branches or CFG['branches']:
  X=np.load(folder/f'X_{branch}.npy',mmap_mode='r')
  log('covariance',session=tag,branch=branch)
  cov=Covariances('oas').transform(X)
  for task in ['grasp','release']:
   for f in folds[task]:
    tr=np.array(f['train']);te=np.array(f['test']);y=labels[tr];yt=labels[te]
    assert not set(groups[tr])&set(groups[te])
    with warnings.catch_warnings(record=True) as ws:
     ts=TangentSpace(metric='riemann');Z=ts.fit_transform(cov[tr],y);V=ts.transform(cov[te]);scale=StandardScaler();Z=scale.fit_transform(Z);V=scale.transform(V)
     for name,est in [('TS+LR',LogisticRegression(max_iter=1000)),('TS+SVM',SVC()),('TS+LDA',LinearDiscriminantAnalysis())]:
      est.fit(Z,y)
      nit=int(np.max(est.n_iter_)) if hasattr(est,'n_iter_') else None
      if name=='TS+LR' and nit>=1000:
       est=LogisticRegression(max_iter=10000);est.fit(Z,y);nit=int(np.max(est.n_iter_));assert nit<10000
      record_fold(rows,preds,name,task,branch,f['fold'],yt,est.predict(V),te,{'n_iter':nit})
     warns.extend([str(z.message) for z in ws])
    del Z,V,ts,scale
    log('ts_fold',session=tag,task=task,branch=branch,fold=f['fold'])
   fb=ns['FilterBank'](sfreq=128.0);B=fb.fit_transform(X)
   for f in folds[task]:
    tr=np.array(f['train']);te=np.array(f['test']);y=labels[tr];yt=labels[te]
    with warnings.catch_warnings(record=True) as ws:
     csp=ns['FBCSP'](n_components=2,reg='ledoit_wolf');Z=csp.fit_transform(B[tr],y);V=csp.transform(B[te])
     for name,est in [('FBCSP+LDA',LinearDiscriminantAnalysis()),('FBCSP+SVM',SVC())]:
      est.fit(Z,y);record_fold(rows,preds,name,task,branch,f['fold'],yt,est.predict(V),te)
     warns.extend([str(z.message) for z in ws])
    log('csp_fold',session=tag,task=task,branch=branch,fold=f['fold'])
   del B
  del cov,X
 dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest.with_suffix('.npz'),**preds)
 save(done,{'config_sha256':CONF_HASH,'patient':row['patient'],'day':int(row['day']),'folds_sha256':sha(folder/'folds.json'),
 'results':rows,'warnings':list(set(warns)),'predictions_sha256':sha(dest.with_suffix('.npz')),'script_sha256':sha(__file__)})
 log('ml_complete',session=tag,rows=len(rows))
def get_eegnet():
 from eegnet_model import EEGNet
 return EEGNet
def eegnet(row,branches=None,fold_limit=5):
 import torch
 from torch.utils.data import DataLoader,TensorDataset
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.use_deterministic_algorithms(True)
 assert torch.cuda.is_available(),'GPU required for the full scheduled EEGNet benchmark'
 folder=OUT/'cache'/key(row);dest=OUT/'eegnet'/key(row);done=dest.with_suffix('.json')
 if done.exists():
  assert json.loads(done.read_text())['config_sha256']==CONF_HASH;log('eegnet_resume',session=key(row));return
 assert json.loads((folder/'prepared.json').read_text())['config_sha256']==CONF_HASH
 labels=np.load(folder/'metadata.npz')['labels'];folds=json.loads((folder/'folds.json').read_text());Net=get_eegnet()
 rows=[];preds={};losses=[]
 for branch in branches or CFG['branches']:
  X=np.load(folder/f'X_{branch}.npy',mmap_mode='r')
  for task in ['grasp','release']:
   for f in folds[task][:fold_limit]:
    tr=np.array(f['train']);te=np.array(f['test']);target=1 if task=='grasp' else 2
    seed=42+f['fold'];torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    a=torch.tensor(np.array(X[tr],dtype=np.float32)).unsqueeze(1).cuda();y=torch.tensor((labels[tr]==3).astype(np.int64)).cuda()
    g=torch.Generator();g.manual_seed(seed+100000)
    dl=DataLoader(TensorDataset(a,y),batch_size=64,shuffle=True,generator=g,num_workers=0)
    net=Net(n_channels=128,input_samples=128,n_classes=2).cuda();opt=torch.optim.Adam(net.parameters(),lr=.001);lossfn=torch.nn.CrossEntropyLoss();net.train()
    t=time.monotonic();lastloss=None
    for epoch in range(30):
     for bx,by in dl:
      opt.zero_grad(set_to_none=True);loss=lossfn(net(bx),by);assert torch.isfinite(loss);loss.backward();opt.step()
     lastloss=float(loss.detach().cpu())
    net.eval();assert not net.training
    chunks=[]
    with torch.inference_mode():
     for b in range(0,len(te),64):
      chunks.append(net(torch.tensor(np.array(X[te[b:b+64]],dtype=np.float32)).unsqueeze(1).cuda()).argmax(1).cpu().numpy())
    yp=np.where(np.concatenate(chunks)==1,3,target)
    record_fold(rows,preds,'EEGNet',task,branch,f['fold'],labels[te],yp,te,{'seed':seed,'epochs':30,'last_batch_loss':lastloss,'train_seconds':time.monotonic()-t})
    log('eegnet_fold',session=key(row),task=task,branch=branch,fold=f['fold'],seconds=time.monotonic()-t)
    del net,opt,dl,a,y;torch.cuda.empty_cache()
 if fold_limit!=5:dest=OUT/'pilot'/key(row);done=dest.with_suffix('.json')
 dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest.with_suffix('.npz'),**preds)
 save(done,{'config_sha256':CONF_HASH,'patient':row['patient'],'day':int(row['day']),'folds_sha256':sha(folder/'folds.json'),'results':rows,
 'torch':torch.__version__,'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(),'eval_mode':True,'deterministic':True,'script_sha256':sha(__file__)})
def main():
 global OUT,MANIFEST_PATH,DATA_ROOT,CONF_HASH
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('mode',choices=['init','prepare','ml','eegnet'])
 ap.add_argument('--manifest',required=True);ap.add_argument('--data-root',required=True)
 ap.add_argument('--output',required=True);ap.add_argument('--index',type=int,default=0)
 args=ap.parse_args();OUT=Path(args.output).resolve();MANIFEST_PATH=Path(args.manifest).resolve();DATA_ROOT=Path(args.data_root).resolve()
 rows=manifest()
 CFG['manifest_sha256']=sha(MANIFEST_PATH)
 CFG['implementation_sha256']=sha(__file__)
 CFG['shared_implementation_sha256']={p:sha(HERE/p) for p in ('recorded_eeg.py','fast_filter.py','model_components.py','eegnet_model.py','config.py')}
 CONF_HASH=hashlib.sha256(json.dumps(CFG,sort_keys=True).encode()).hexdigest()
 if args.mode=='init':
  import importlib.metadata
  save(OUT/'analysis_plan.json',{'config':CFG,'config_sha256':CONF_HASH,'n_sessions':len(rows),'versions':{n:importlib.metadata.version(n) for n in ['numpy','scipy','scikit-learn','pyriemann','mne','pyxdf']},'python':sys.version})
  save(OUT/'manifest.json',{'sessions':rows,'source_manifest_sha256':sha(MANIFEST_PATH)});return
 with threadpool_limits(THREADS):
  row=rows[args.index]
  if args.mode=='prepare':prepare(row)
  elif args.mode=='ml':ml(row)
  else:eegnet(row)
if __name__=='__main__':main()
