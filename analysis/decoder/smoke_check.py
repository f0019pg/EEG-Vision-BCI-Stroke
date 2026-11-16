"""Small deterministic integrity checks; no study data or hardware required."""
import json
import numpy as np
import mne
from pyriemann.estimation import Covariances
from fast_filter import filter_notch_bandpass
import recorded_eeg as replay
import benchmark

def main():
    rng=np.random.default_rng(20261116)
    windows=rng.normal(size=(4,128,250))+np.sin(2*np.pi*10*np.arange(250)/250)
    padded=np.concatenate([windows[...,::-1],windows,windows[...,::-1]],axis=-1)
    expected=mne.filter.notch_filter(padded,Fs=250,freqs=(60.,120.),verbose=False)
    expected=mne.filter.filter_data(expected,sfreq=250,l_freq=4,h_freq=35,method='fir',verbose=False)
    actual=filter_notch_bandpass(padded,250)
    signal_error=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
    assert signal_error<1e-10
    a=actual-actual.mean(axis=1,keepdims=True); e=expected-expected.mean(axis=1,keepdims=True)
    a=mne.filter.resample(a[:,:,250:500],down=250/128,npad='auto',axis=2)
    e=mne.filter.resample(e[:,:,250:500],down=250/128,npad='auto',axis=2)
    ac=Covariances('oas').transform(a);ec=Covariances('oas').transform(e)
    covariance_error=float(np.linalg.norm(ac-ec)/np.linalg.norm(ec));assert covariance_error<1e-10

    # Overlapping windows of a cue trial cannot occur in training and test together.
    groups=np.repeat(np.arange(40),31);labels=np.repeat(np.tile([1,3],20),31)
    features=np.column_stack([np.ones(len(groups)),np.zeros(len(groups)),np.ones(len(groups))])
    folds=benchmark.make_folds(labels,groups,features,1)
    test=[]
    for fold in folds:
        assert not set(fold['train_groups'])&set(fold['test_groups'])
        test.extend(fold['test'])
    assert sorted(test)==list(range(len(groups)))

    # Failed evaluable trials remain in accuracy and success denominators.
    pred=np.array([1,1,1,1,1,1,1,1,1,3]);groups=np.repeat([0,1],5)
    ends=np.tile(np.arange(1,6)/10,2);labels=np.ones(10,dtype=int)
    trials=[{'trial':0,'target':1},{'trial':1,'target':1},{'trial':2,'target':1}]
    metrics=replay.metrics(pred,np.array([3,3]),np.ones(10,dtype=bool),np.ones(2,dtype=bool),labels,groups,ends,trials,1)
    assert metrics['trials_evaluable']==2 and metrics['trials_not_evaluable']==1
    assert metrics['success_pct']==50 and metrics['recall_pct']==90
    assert metrics['balanced_accuracy_pct']==95 and metrics['latency_s']==.5
    # Intervening non-target predictions do not reset accumulated evidence.
    rr=replay.threshold_rows(np.array([1,3,1,3,1,1,1]),np.ones(7,dtype=bool),np.zeros(7,dtype=int),np.arange(1,8)/10,[{'trial':0,'target':1}],1)
    assert rr[0]['success'] and rr[0]['latency_s']==.7
    # A half-open sample limit allows an end exactly at the boundary.
    specs=[{'group':0,'end':1000},{'group':0,'end':1025},{'group':1,'end':1100}]
    keep=replay.rest_integrity_mask(specs,[{'rest':0,'marker_sample':750}],[{'marker_sample':750,'end_exclusive':1000,'expected_excluded_windows':1}])
    assert keep.tolist()==[True,False,True]
    output={'status':'passed','signal_relative_error':signal_error,'covariance_relative_error':covariance_error,'checks':['FIR and OAS equivalence','trial-group disjointness and one test fold per window','failed/evaluable trial denominators','non-reset accumulation','exclusive sample boundary']}
    print(json.dumps(output,indent=2));return output

if __name__=='__main__':main()
