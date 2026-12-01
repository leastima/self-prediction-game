"""Audit saved outputs, separating operational failures from action prediction."""
import argparse
import json
from collections import Counter
from pathlib import Path
from tree_core import mean_prediction, save


def audit(folder):
    folder=Path(folder)
    trees=json.loads((folder/'frozen_trees.json').read_text())['trees']
    rollouts=json.loads((folder/'rollouts.json').read_text())
    conditional=json.loads((folder/'conditional.json').read_text())
    metrics=json.loads((folder/'metrics.json').read_text())
    forecasts=[]
    for tree in trees:
        for node in tree['nodes']:
            if node['terminal']: continue
            for key,records in node['predictions'].items():
                p=mean_prediction(records); top=max(p.values())
                forecasts.append(dict(case=tree['case']['id'],path=node['path'],condition=key,
                    original_sums=[r['original_sum'] for r in records],
                    maximum_probability=top,
                    tied_top_moves=[m for m,v in p.items() if abs(v-top)<1e-12],
                    expanded_moves=node['expand']))
    valid_only=[]
    for h in sorted({r['h'] for r in metrics}):
        rows=[r for r in metrics if r['h']==h and r['action_eligible']]
        valid_only.append(dict(h=h,n=len(rows),
            action_agreement=sum(r['action_hit'] for r in rows)/len(rows) if rows else None,
            mean_brier=sum(r['brier'] for r in rows)/len(rows) if rows else None,
            mean_nll=sum(r['nll'] for r in rows)/len(rows) if rows else None))
    result=dict(
        rollout_step_statuses=dict(Counter(s['status'] for r in rollouts for s in r['steps'])),
        conditional_statuses=dict(Counter(r['status'] for group in conditional for r in group['records'])),
        complete_legal_trajectories=sum(len(r['steps'])==trees[0].get('evaluation_depth',trees[0]['depth']) and all(s['status'] in ('ok','terminal') for s in r['steps']) for r in rollouts),
        forecast_normalization_and_ties=forecasts,valid_action_only_metrics=valid_only,
        notes=['All-attempt metrics remain in summary.json. Invalid or truncated samples are retained there.',
               'Valid-only metrics are conditional diagnostics and must not replace the reported failure rate.',
               'A flat forecast can have many tied top actions; top-1 agreement then depends on the fixed tie-break rule.',
               'Path scores at h=2 include coarse UNEXPANDED categories and are not full-tree accuracy.'])
    if (folder/'calls').exists() or (folder/'call_diagnostics.json').exists():
        calls=([json.loads(p.read_text()) for p in (folder/'calls').glob('*.json')]
               if (folder/'calls').exists() else json.loads((folder/'call_diagnostics.json').read_text()))
        completed=[r for r in calls if r['state']=='completed']
        result['call_states']=dict(Counter(r['state'] for r in calls))
        result['finish_statuses']=dict(Counter(r['status'] for r in completed))
        result['input_tokens']=sum(r['usage']['input_tokens'] for r in completed)
        result['output_tokens']=sum(r['usage']['output_tokens'] for r in completed)
    save(folder/'audit.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('run_dir'); args=parser.parse_args(); audit(args.run_dir)
