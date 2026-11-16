"""Summarize stored Code03/04 predictions; these are not Table 3 EEG reanalyses."""
from pathlib import Path
import argparse, json

def summarize(path, rehabilitation=False):
    import numpy as np
    with np.load(path,allow_pickle=True) as z:
        def accuracy(active_key,rest_key,active_label,object_index=None):
            active=z[active_key];rest=z[rest_key]
            a=active!=-1;r=rest!=-1
            if object_index is not None:
                a &= z['obj_indexes_grasp' if active_label==1 else 'obj_indexes_release']==object_index
                r &= z['obj_indexes_rest']==object_index
            if not a.any() or not r.any():return None
            return .5*(float(np.mean(active[a]==active_label))+float(np.mean(rest[r]==3)))
        result={'source':str(Path(path).resolve()),'unit':'fraction','metrics':'Balanced accuracy from saved online predictions',
                'grasp_balanced_accuracy':accuracy('pred_grasps','pred_rests_g',1),
                'release_balanced_accuracy':accuracy('pred_releases','pred_rests_r',2),'objects':[]}
        for obj in range(4):
            result['objects'].append({'object':str(z['obj_order_list'][obj]),
                'grasp_balanced_accuracy':accuracy('pred_grasps','pred_rests_g',1,obj),
                'release_balanced_accuracy':accuracy('pred_releases','pred_rests_r',2,obj)})
        if rehabilitation:
            timeout=np.asarray(z['is_timeout_list'])
            result['non_timeout_fraction']=float(1-np.sum(timeout)/len(timeout)) if len(timeout) else None
        return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--test-results');ap.add_argument('--rehab-results');ap.add_argument('--output')
    args=ap.parse_args()
    if not (args.test_results or args.rehab_results):ap.error('Supply --test-results and/or --rehab-results')
    out={}
    if args.test_results:out['no_robot_test']=summarize(args.test_results)
    if args.rehab_results:out['robot_rehabilitation']=summarize(args.rehab_results,True)
    text=json.dumps(out,indent=2,ensure_ascii=False);print(text)
    if args.output:Path(args.output).write_text(text,encoding='utf-8')

if __name__=='__main__':main()
