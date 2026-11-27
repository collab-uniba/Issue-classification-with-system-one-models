import os
os.environ.setdefault('USE_TF', '0')
import argparse, json, time, csv
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from tqdm.auto import tqdm
from laya import Router

DESCRIPTIONS = {
    'bug': 'This is used to identify an issue report that describes a problem or error within the software or codebase. It indicates that something is not functioning as intended or producing unexpected results. This reports help developers identify and fix issues to improve the overall quality and reliability of the software.',
    'feature': 'This label is applied to an issue report that suggests the addition or enhancement of a new capability or functionality within the software. It indicates a request for the implementation of a specific feature that does not currently exist. Feature requests help the development team understand the needs and requirements of the users and can influence the future development roadmap.',
    'question': 'This label is used when a user or contributor has a query or needs clarification regarding the software or codebase. It indicates that the issue report is seeking information, guidance, or assistance. Questions can be related to functionality, usage, best practices, or any other topic that requires clarification.',
}

def make_question(labels):
    return {'issue_type': {'type': 'choice', 'instructions': 'Which type of GitHub issue report is this?', 'criteria': {l: DESCRIPTIONS[l] for l in labels}}}

def make_state(row, args):
    return {k: '' if pd.isna(row[c]) else str(row[c]) for k,c in [('title',args.title_col),('body',args.body_col)]}

def chunks(args):
    cols = {args.title_col,args.body_col,args.label_col,args.id_col}
    offset = 0
    for df in pd.read_csv(args.test, usecols=lambda c: c in cols, dtype='string', chunksize=args.read_chunk):
        df['_row'] = np.arange(offset,offset+len(df)); offset += len(df)
        df['_id'] = df[args.id_col] if args.id_col in df else df['_row']
        df[args.label_col] = df[args.label_col].str.strip().str.lower()
        if args.map_enhancement:
            df[args.label_col] = df[args.label_col].replace({'enhancement':'feature'})
        yield df

def ece_score(conf, correct):
    conf=np.asarray(conf); correct=np.asarray(correct)
    bins=np.minimum((conf*10).astype(int),9)
    return float(sum(m.mean()*abs(conf[m].mean()-correct[m].mean()) for i in range(10) if (m:=bins==i).any()))

def main():
    run_start = time.perf_counter()
    p=argparse.ArgumentParser()
    p.add_argument('--test',required=True)
    p.add_argument('--out',default='runs/laya_router_cpu')
    p.add_argument('--labels',nargs='+',choices=list(DESCRIPTIONS),default=['bug','feature','question'])
    for name in ['title','body','label','id']:
        p.add_argument('--'+name+'-col',default=name)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--model-path', required=False)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--read-chunk',type=int,default=1000)
    p.add_argument('--limit',type=int,default=None)
    p.add_argument('--map-enhancement',action='store_true')
    args=p.parse_args()
    if min(args.batch_size,args.threads,args.read_chunk)<=0 or (args.limit is not None and args.limit<=0): p.error('Sizes must be positive')
    if len(set(args.labels))!=len(args.labels): p.error('Duplicate labels')
    torch.set_num_threads(args.threads); torch.set_num_interop_threads(1)
    counts=pd.Series(dtype='int64')
    for df in chunks(args):
        counts=counts.add(df[args.label_col].fillna('<missing>').value_counts(),fill_value=0)
    print('Label distribution:',counts.to_dict(),flush=True)
    missing=set(args.labels)-set(counts.index)
    if missing: raise ValueError(f'Missing evaluation classes: {missing}')
    excluded=counts[~counts.index.isin(args.labels)]
    print('Excluded labels:',excluded.to_dict(),flush=True)
    total=int(counts.reindex(args.labels).sum())
    if args.limit: total=min(total,args.limit)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    path=out/'predictions_zeroshot.csv'
    if path.exists(): raise FileExistsError(f'{path} already exists; choose a new --out to avoid overwriting')
    q=make_question(args.labels)
    load_start = time.perf_counter()
    if args.model_path:
        print(f"Loading fine-tuned model: {args.model_path}")

        router = Router(
        models={"english": args.model_path},
        device="cpu",
        preload=False,
        max_loaded=1
        )

        tag = "finetuned"

    else:
        print("Loading default pretrained Laya model")

        router = Router(
        device="cpu",
        preload=False,
        max_loaded=1
        )

        tag = "zeroshot"

    router.preload(["english"])
    model_loading_seconds = time.perf_counter() - load_start
    print(f'Model loading: {model_loading_seconds:.2f} seconds', flush=True)
    evaluation_start = time.perf_counter()
    times=[]; done=0; inference_seconds=0.0
    fields=['id','row_index','reference','prediction','confidence','probabilities','batch_latency_ms','batch_size','amortized_latency_ms']
    try:
        with path.open('w',newline='',encoding='utf-8') as f, tqdm(total=total,unit='issue') as progress:
            writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
            for df in chunks(args):
                df=df[df[args.label_col].isin(args.labels)]
                for start in range(0,len(df),args.batch_size):
                    batch=df.iloc[start:start+min(args.batch_size,total-done)]
                    if batch.empty: continue
                    requests=[{'state':make_state(row,args),'questions':q,'model':'english'} for _,row in batch.iterrows()]
                    t=time.perf_counter()
                    with torch.inference_mode(): results=router.predict_batch(requests,batch_size=args.batch_size)
                    ms=(time.perf_counter()-t)*1000
                    if len(results)!=len(batch): raise RuntimeError('Prediction count mismatch')
                    records=[]
                    for (_,row),res in zip(batch.iterrows(),results):
                        ans=res['answers']['issue_type']; pred=ans['choice']; probs={k:float(v) for k,v in ans['probabilities'].items()}
                        if pred not in args.labels: raise ValueError(f'Unexpected prediction: {pred}')
                        records.append(dict(id=row['_id'],row_index=row['_row'],reference=row[args.label_col],prediction=pred,confidence=probs[pred],probabilities=json.dumps(probs),batch_latency_ms=ms,batch_size=len(batch),amortized_latency_ms=ms/len(batch)))
                    writer.writerows(records); f.flush(); times.append(ms); inference_seconds += ms/1000; done+=len(batch)
                    progress.update(len(batch)); progress.set_postfix(issues_s=round(done/inference_seconds,2))
                    if done>=total: break
                if done>=total: break
    finally:
        evaluation_wall_seconds = time.perf_counter() - evaluation_start
        router.unload()
    pred=pd.read_csv(path,usecols=['reference','prediction','confidence'])
    report=classification_report(pred.reference,pred.prediction,labels=args.labels,output_dict=True,zero_division=0)
    correct=(pred.reference==pred.prediction).values
    metrics={'tag':'zeroshot','device':'cpu','model':'english','n':len(pred),'batch_size':args.batch_size,'threads':args.threads,'accuracy':float(correct.mean()),'macro_f1':report['macro avg']['f1-score'],'weighted_f1':report['weighted avg']['f1-score'],'per_class_f1':{l:report[l]['f1-score'] for l in args.labels},'classification_report':report,'ece':ece_score(pred.confidence,correct),'total_inference_seconds':sum(times)/1000,'throughput_issues_per_second':len(pred)/(sum(times)/1000),'amortized_latency_ms':sum(times)/len(pred),'batch_latency_ms_p50':float(np.percentile(times,50)),'batch_latency_ms_p95':float(np.percentile(times,95)),'confusion_matrix':confusion_matrix(pred.reference,pred.prediction,labels=args.labels).tolist(),'labels':args.labels,'args':vars(args)}
    pd.DataFrame(report).T.to_csv(out/'classification_report.csv')
    print(classification_report(pred.reference,pred.prediction,labels=args.labels,digits=4,zero_division=0))
    total_runtime_seconds = time.perf_counter() - run_start
    timing = {
        'model_loading_seconds': model_loading_seconds,
        'total_inference_seconds': inference_seconds,
        'evaluation_wall_seconds': evaluation_wall_seconds,
        'total_runtime_seconds': total_runtime_seconds,
        'average_inference_seconds_per_issue': inference_seconds / done,
        'throughput_issues_per_second': done / inference_seconds,
        'batch_latency_ms_p50': float(np.percentile(times, 50)),
        'batch_latency_ms_p95': float(np.percentile(times, 95)),
    }
    metrics.update(timing)
    (out/'metrics_zeroshot.json').write_text(json.dumps(metrics,indent=2))
    (out/'timing_zeroshot.json').write_text(json.dumps(timing,indent=2))
    print(json.dumps(metrics,indent=2))
    print(f"Total inference: {inference_seconds:.2f}s ({inference_seconds/60:.2f} min)")
    print(f"Evaluation wall time: {evaluation_wall_seconds:.2f}s")
    print(f"Total runtime: {total_runtime_seconds:.2f}s ({total_runtime_seconds/60:.2f} min)")

if __name__=='__main__': main()
