"""Matched-cohort judge evaluation and task-cluster bootstrap, no API calls.
Run from repo root. Uses the existing metrics.py definitions.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from metrics import evaluate

MODELS = ("nvidia/nemotron-3.5-lightning-30b-a3b",
          "nvidia/nemotron-3-ultra-550b-a55b", "gemma-4-31b-it")
SHORT = ("Lightning", "Ultra", "Gemma31")
MODES = ("pointwise", "rubric")
METRICS = ("accuracy", "cohen_kappa", "false_approval_rate", "ece")


def read(path):
    with open(path) as f:
        for line in f:
            # Ignore a partially written final line in a live output file.
            if line.endswith('\n') and line.strip():
                yield json.loads(line)


def vote(rows):
    passes = sum(r['verdict'] == 'PASS' for r in rows)
    return ('PASS' if passes >= 2 else 'FAIL', 100 * max(passes, 3-passes) / 3)


def interval(values):
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    def q(p):
        i = (len(v)-1)*p
        lo = int(i)
        hi = min(lo+1, len(v)-1)
        return v[lo]+(i-lo)*(v[hi]-v[lo])
    return {'low': q(.025), 'high': q(.975), 'valid_replicates': len(v)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trajectories')
    p.add_argument('judgments', nargs='+')
    p.add_argument('--output', required=True)
    p.add_argument('--bootstrap', type=int, default=2000)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    if a.bootstrap < 1:
        p.error('--bootstrap must be positive')
    traj = {}
    for t in read(a.trajectories):
        tid = t['traj_id']
        if tid in traj or type(t['verifier_pass']) is not bool:
            raise ValueError(f'Duplicate ID or invalid truth: {tid}')
        traj[tid] = t
    judgments = {}
    for path in a.judgments:
        for r in read(path):
            if r['mode'] not in MODES or r['judge_model'] not in MODELS:
                continue
            key = (r['traj_id'], r['judge_model'], r['mode'])
            if key[0] not in traj or key in judgments:
                raise ValueError(f'Unknown trajectory or duplicate judgment: {key}')
            if r['verdict'] not in ('PASS', 'FAIL') or type(r['confidence']) not in (int,float) or not 0 <= r['confidence'] <= 100:
                raise ValueError(f'Invalid judgment: {key}')
            judgments[key] = r
    coverage = {f'{s}/{m}': sum((tid,j,m) in judgments for tid in traj)
                for s,j in zip(SHORT,MODELS) for m in MODES}
    ids = sorted(tid for tid in traj if all((tid,j,m) in judgments for j in MODELS for m in MODES))
    if not ids:
        raise ValueError('No trajectories with all six judgments')
    truth = ['PASS' if traj[t]['verifier_pass'] else 'FAIL' for t in ids]
    data = {}
    for m in MODES:
        for s,j in zip(SHORT,MODELS):
            rows = [judgments[t,j,m] for t in ids]
            data[s,m] = ([r['verdict'] for r in rows], [r['confidence'] for r in rows])
        votes = [vote([judgments[t,j,m] for j in MODELS]) for t in ids]
        data['Ensemble',m] = ([v[0] for v in votes], [v[1] for v in votes])
    def scores(indices):
        actual = [truth[i] for i in indices]
        return {k:evaluate(actual,[pred[i] for i in indices],[conf[i] for i in indices])
                for k,(pred,conf) in data.items()}
    def differences(s):
        d = {}
        for model in (*SHORT,'Ensemble'):
            d[f'{model}: rubric minus pointwise'] = s[model,'rubric']['accuracy']-s[model,'pointwise']['accuracy']
        for m in MODES:
            for model in SHORT:
                d[f'{m}: Ensemble minus {model}'] = s['Ensemble',m]['accuracy']-s[model,m]['accuracy']
        return d
    observed = scores(list(range(len(ids))))
    # Resample task clusters within environment, preserving all matched agent
    # trajectories and sharing each bootstrap draw across all judge methods.
    clusters = defaultdict(lambda: defaultdict(list))
    for i,tid in enumerate(ids):
        t = traj[tid]
        clusters[t['env']][t['task_id']].append(i)
    strata = [list(clusters[e].values()) for e in sorted(clusters)]
    rng = random.Random(a.seed)
    distributions = defaultdict(list)
    deltas = defaultdict(list)
    for _ in range(a.bootstrap):
        sample = [i for groups in strata for group in rng.choices(groups,k=len(groups)) for i in group]
        s = scores(sample)
        for k, v in s.items():
            for metric in METRICS:
                distributions[k,metric].append(v[metric])
        for k,v in differences(s).items():
            deltas[k].append(v)
    result = {
        'design': 'Complete-case cohort across all 3 judges and both modes; majority vote within mode; ensemble confidence = winning vote fraction (heuristic, not calibrated probability); percentile 95% task-cluster bootstrap stratified by environment; accuracy differences paired on identical resamples.',
        'bootstrap_replicates': a.bootstrap, 'seed': a.seed,
        'total_trajectories': len(traj), 'coverage': coverage,
        'matched_n': len(ids), 'matched_ids': ids,
        'matched_by_environment': dict(Counter(traj[t]['env'] for t in ids)),
        'matched_by_agent': dict(Counter(traj[t]['policy_model'] for t in ids)),
        'matched_verifier_labels': dict(Counter(truth)),
        'task_clusters_by_environment': {e:len(c) for e,c in sorted(clusters.items())},
        'always_pass_accuracy': truth.count('PASS')/len(truth),
        'metrics': {f'{k[0]}/{k[1]}': {'estimate':v, 'ci95':{m:interval(distributions[k,m]) for m in METRICS}} for k,v in observed.items()},
        'accuracy_differences': {k:{'estimate':v,'ci95':interval(deltas[k])} for k,v in differences(observed).items()},
    }
    out = Path(a.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(f'Complete-case cohort: {len(ids)}/{len(traj)} trajectories; always-PASS accuracy {result["always_pass_accuracy"]:.2%}')
    print('Judge / method | Accuracy [95% CI] | Kappa | FAR')
    for k,v in observed.items():
        ci = result['metrics'][f'{k[0]}/{k[1]}']['ci95']['accuracy']
        fmt = lambda x: 'N/A' if x is None else f'{x:.3f}'
        print(f'{k[0]:10} {k[1]:9} | {v["accuracy"]:.2%} [{ci["low"]:.2%}, {ci["high"]:.2%}] | {fmt(v["cohen_kappa"])} | {fmt(v["false_approval_rate"])}')
    print('Saved:',out)

if __name__ == '__main__':
    main()
