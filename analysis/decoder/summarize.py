"""Reconstruct Tables 2–3 and Figure 4 from completed, included sessions."""
from pathlib import Path
import argparse, itertools, json
import numpy as np
import pandas as pd
from scipy import stats

MODELS=['TS+LR','TS+SVM','TS+LDA','EEGNet','FBCSP+LDA','FBCSP+SVM']
TASKS=['grasp','release']
METRICS=['balanced_accuracy_pct','success_pct','latency_s']

def holm(p):
    p=np.asarray(p); order=np.argsort(p)
    q=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    out=np.zeros(len(p));out[order]=q
    return out

def infer(table2):
    participant=table2.groupby(['patient','task','model']).accuracy.mean().reset_index()
    tests={}; pairs=[]
    for task in TASKS:
        a=participant[participant.task==task].pivot(index='patient',columns='model',values='accuracy')[MODELS]
        assert not a.isna().any().any(), 'Participant missing a model/task'
        f=stats.friedmanchisquare(*[a[m] for m in MODELS]);ranks=stats.rankdata(a.to_numpy(),axis=1)
        rng=np.random.default_rng(20261028); exceed=0; B=99999;n,k=ranks.shape
        observed=float(np.sum(ranks.sum(axis=0)**2))
        for start in range(0,B,5000):
            size=min(5000,B-start); perm=np.argsort(rng.random((size,n,k)),axis=2)
            rr=np.take_along_axis(np.broadcast_to(ranks,(size,n,k)),perm,axis=2)
            exceed+=int(np.sum(np.sum(rr.sum(axis=1)**2,axis=1)>=observed-1e-12))
        tests[task]={'statistic':float(f.statistic),'asymptotic_p':float(f.pvalue),
                     'randomization_p':(exceed+1)/(B+1),'randomization_draws':B,'randomization_seed':20261028}
        signs=np.array(list(itertools.product([-1,1],repeat=len(a))))
        for model in MODELS[1:]:
            d=(a['TS+LR']-a[model]).to_numpy()*100
            p=float(np.mean(np.abs(np.mean(signs*d,axis=1))>=abs(d.mean())-1e-12))
            pairs.append({'task':task,'model':model,'difference_pp':float(d.mean()),'p_exact':p})
    for r,q in zip(pairs,holm([r['p_exact'] for r in pairs])):r['p_holm']=float(q)
    return {'friedman':tests,'pairwise':pairs}

def table2_summary(df):
    rows=[]
    assert not df.duplicated(['patient','day','task','model']).any()
    for task in TASKS:
        for model in MODELS:
            vals=df[(df.task==task)&(df.model==model)].accuracy.to_numpy()*100
            assert len(vals)>1 and np.isfinite(vals).all()
            rows.append({'analysis':'included_sessions','task':task,'model':model,'n_sessions':len(vals),'mean':float(vals.mean()),'sd':float(vals.std(ddof=1))})
    return pd.DataFrame(rows)

def table3_summary(df):
    assert not df.duplicated(['patient','day','task']).any()
    rows=[]
    for task in TASKS:
        block=df[df.task==task]
        for metric in METRICS:
            vals=block[metric].dropna().to_numpy()
            rows.append({'analysis':'included_sessions','task':task,'metric':metric,'n_sessions':len(block),'n_valid':len(vals),'mean':float(vals.mean()) if len(vals) else np.nan,'sd':float(vals.std(ddof=1)) if len(vals)>1 else np.nan})
    return pd.DataFrame(rows)

def collect_benchmark(root,rows):
    all_folds=[]
    for row in rows:
        tag=f"{row['patient']}_{row['day']}"
        for stage in ['ml','eegnet']:
            result=json.loads((root/stage/f'{tag}.json').read_text(encoding='utf-8'))
            assert result['patient']==row['patient'] and int(result['day'])==int(row['day'])
            pred=np.load(root/stage/f'{tag}.npz',allow_pickle=False)
            for fold in result['results']:
                if fold['branch']!='corrected':continue
                arr=pred[f"corrected__{fold['task']}__{fold['model']}__f{fold['fold']}"]
                assert abs(float(np.mean(arr[:,1]==arr[:,2]))-fold['accuracy'])<1e-14
                all_folds.append({'patient':row['patient'],'day':row['day'],**fold})
    folds=pd.DataFrame(all_folds)
    keys=['patient','day','task','model']
    assert not folds.duplicated(keys+['fold']).any()
    assert folds.groupby(keys).size().eq(5).all()
    assert len(folds)==len(rows)*2*6*5, 'Incomplete benchmark'
    return folds.groupby(keys,as_index=False)[['accuracy','balanced_accuracy']].mean()

def collect_replay(root,rows):
    results=[]
    for row in rows:
        tag=f"{row['patient']}_{row['day']}"
        result=json.loads((root/'sessions'/f'{tag}.json').read_text(encoding='utf-8'))
        assert result['patient']==row['patient'] and int(result['day'])==int(row['day'])
        for code,task in [('1','grasp'),('2','release')]:
            r=result['branches']['corrected_padding_six_seconds'][code]
            evaluated=[x for x in r['trials'] if x['evaluable']]
            successes=[x for x in evaluated if x['success']]
            assert len(evaluated)==r['trials_evaluable'] and len(successes)==r['trials_successful']
            if evaluated:assert abs(100*len(successes)/len(evaluated)-r['success_pct'])<1e-12
            if successes:assert abs(np.mean([x['latency_s'] for x in successes])-r['latency_s'])<1e-12
            results.append({'patient':row['patient'],'day':row['day'],'task':task,**{k:v for k,v in r.items() if k!='trials'}})
    return pd.DataFrame(results)

def figure4(table2,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({'font.family':'Arial','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,'svg.fonttype':'none','pdf.fonttype':42})
    colors={'grasp':'#64A58B','release':'#E6A273'}
    fig,ax=plt.subplots(figsize=(8.5,3.7))
    for ti,task in enumerate(TASKS):
        vals=[table2[(table2.task==task)&(table2.model==m)].accuracy.to_numpy()*100 for m in MODELS]
        bp=ax.boxplot(vals,positions=np.arange(6)+(ti-.5)*.34,widths=.28,patch_artist=True,showmeans=True,
            boxprops={'linewidth':.8},medianprops={'color':'#9F263D','linewidth':1.4},
            meanprops={'marker':'D','markerfacecolor':'#E7BE48','markeredgecolor':'#6B5925','markersize':4},
            whiskerprops={'color':'#53616A','linewidth':.8},capprops={'color':'#53616A','linewidth':.8},
            flierprops={'marker':'o','markersize':2.6,'markerfacecolor':'none','markeredgecolor':'#6D7880','markeredgewidth':.65})
        for j,patch in enumerate(bp['boxes']):
            patch.set_facecolor(colors[task]);patch.set_edgecolor('#AD3B4D' if j==0 else '#53616A');patch.set_linewidth(1.5 if j==0 else .8)
    ax.set_xticks(np.arange(6),MODELS);ax.set_ylim(0,103);ax.set_yticks(np.arange(0,101,20))
    ax.set_ylabel('Decoding accuracy (%)');ax.grid(axis='y',alpha=.13);ax.set_axisbelow(True)
    ax.legend(handles=[Patch(facecolor=colors[t],edgecolor='none',label=t.title()) for t in TASKS],loc='upper right',ncol=2,frameon=False,bbox_to_anchor=(1,1.13))
    fig.subplots_adjust(left=.10,right=.99,bottom=.17,top=.89)
    for ext in ['png','svg','pdf']:fig.savefig(output/f'Figure4.{ext}',dpi=600,facecolor='white')
    plt.close(fig)

def main():
    from config import load_manifest
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',required=True);ap.add_argument('--data-root',required=True)
    ap.add_argument('--benchmark-results',required=True);ap.add_argument('--replay-results',required=True)
    ap.add_argument('--output',required=True)
    args=ap.parse_args();rows=load_manifest(args.manifest,args.data_root);output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    t2=collect_benchmark(Path(args.benchmark_results),rows);t3=collect_replay(Path(args.replay_results),rows)
    t2.to_csv(output/'table2_session_results.csv',index=False);t3.to_csv(output/'table3_session_results.csv',index=False)
    table2_summary(t2).to_csv(output/'Table2.csv',index=False);table3_summary(t3).to_csv(output/'Table3.csv',index=False)
    (output/'table2_statistics.json').write_text(json.dumps(infer(t2),indent=2),encoding='utf-8')
    figure4(t2,output)

if __name__=='__main__':main()
