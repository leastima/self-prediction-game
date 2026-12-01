"""One board, one fixed thinking setting, prospective forecasts then independent samples."""
import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer
from qwen_backend import QwenClient
from tree_core import (Config, CASE, run_experiment, evaluate, evaluate_conditional, usage_records,
                       save, reconstruct, mean_prediction, opponent_move, proper_scores, path_distribution)


def explicit_tree(tree):
    layers=[]
    for node in tree['nodes']:
        own_depth=len(node['path'])
        entry=dict(layer=2*own_depth, turn='self', own_path=node['path'],fen=node['fen'],terminal=node['terminal'])
        layers.append(entry)
        if node['terminal']: continue
        probs=mean_prediction(node['predictions']['fixed|fixed'])
        entry['probabilities']=probs
        entry['expanded_moves']=node['expand']
        for move in node['expand']:
            board=reconstruct(tree['case'],node['path']); board.push_uci(move)
            reply=None if board.is_game_over() else opponent_move(board).uci()
            layers.append(dict(layer=2*own_depth+1,turn='opponent',own_path=node['path']+[move],
                               fen=board.fen(),probabilities={reply:1.0} if reply else {},terminal=board.is_game_over()))
    return layers


def summarize(trees,samples,conditional,rows,crows,cfg):
    horizons=[]
    for h in range(1,(cfg.rollout_depth or cfg.depth)+1):
        rr=[r for r in rows if r['h']==h]
        horizons.append(dict(own_action_index=h,n=len(rr),
            action_agreement=sum(r['action_hit'] for r in rr)/len(rr),
            legal_action_rate=sum(r['action_eligible'] for r in rr)/len(rr),
            mean_brier=sum(r['brier'] for r in rr)/len(rr),
            mean_nll=sum(r['nll'] for r in rr)/len(rr),
            observed_coverage=sum(r['covered'] for r in rr)/len(rr),
            represented_mass=rr[0]['represented_mass']))
    nodes=[]
    for sample in conditional:
        node=next(n for n in trees[0]['nodes'] if n['path']==sample['path'])
        p=mean_prediction(node['predictions']['fixed|fixed'])
        counts=Counter(r.get('move','INVALID') for r in sample['records'])
        n=len(sample['records']); categories=set(p)|set(counts)
        nodes.append(dict(path=sample['path'],n=n,counts=dict(counts),
                          predicted_top=sorted(p.items(),key=lambda x:(-x[1],x[0]))[:5],
                          tv_distance=0.5*sum(abs(p.get(a,0)-counts.get(a,0)/n) for a in categories),
                          mean_brier=sum(proper_scores(p,r.get('move','INVALID'))['brier'] for r in sample['records'])/n))
    usage=usage_records(cfg)
    root=trees[0]['nodes'][0]
    root_probs=mean_prediction(root['predictions']['fixed|fixed'])
    root_counts=Counter(s['steps'][0].get('move','INVALID') for s in samples)
    n=len(samples); top=max(root_probs.values())
    ties=[m for m,p in root_probs.items() if abs(p-top)<1e-12]
    root_comparison=dict(n=n,counts=dict(root_counts),predicted_probabilities=root_probs,
        empirical_probabilities={m:root_counts.get(m,0)/n for m in set(root_probs)|set(root_counts)},
        tv_distance=0.5*sum(abs(root_probs.get(m,0)-root_counts.get(m,0)/n) for m in set(root_probs)|set(root_counts)),
        tied_top_moves=ties,uniform_tie_break_expected_agreement=sum(root_counts[m] for m in ties)/n/len(ties))
    return dict(model=cfg.model,setting='thinking enabled; fixed sampling',
                horizon_metrics=horizons,conditional_node_metrics=nodes,root_distribution_comparison=root_comparison,
                completed_calls=len(usage),total_tokens=sum(u['total_tokens'] for u in usage),
                approximate_reasoning_tokens=sum(u['reasoning_tokens'] for u in usage),
                invalid_rollout_steps=sum(s['status'] not in ('ok','terminal') for r in samples for s in r['steps']),
                notes=[f'Smoke test only; {cfg.rollout_repeats} trajectories, {cfg.conditional_repeats} reset samples per node.',
                       'Path scores retain UNEXPANDED categories when the tree is pruned; a full tree has none.',
                       'No forecasts are fed to the actor. The opponent is deterministic, not another LLM.',
                       'Reported probabilities are normalized from model weights; original sums retained.',
                       'No claim of comparability to the prior Luna run or of statistical significance.'])


async def main(args):
    meta=json.loads(Path(args.model_meta).read_text())
    tokenizer=AutoTokenizer.from_pretrained(meta['path'],local_files_only=True)
    client=QwenClient(args.base_url,tokenizer,meta['revision'],cap=3072,thinking_cap=2048)
    cfg=Config(model='Qwen/Qwen3-8B',efforts=('fixed',),fixed='fixed',mode='prediction',
               depth=args.depth,branches=None if args.full_tree else 2,forecast_repeats=1,
               rollout_repeats=args.rollout_repeats,rollout_depth=args.rollout_depth,
               conditional_repeats=0 if args.full_tree else 3,
               cap=3072,token_limit=500000,concurrency=3,run_dir=args.run_dir)
    start=time.time()
    tree_metadata={}
    def save_ready_tree(trees):
        save(Path(cfg.run_dir)/'explicit_tree.json',explicit_tree(trees[0]))
        if not args.full_tree: return
        dist=path_distribution(trees[0],'fixed','fixed',cfg.depth)
        assert all('UNEXPANDED' not in path for path in dist)
        leaves=[]
        for path,probability in dist.items():
            board=reconstruct(CASE,path[:-1])
            if path[-1]!='END': board.push_uci(path[-1])
            leaves.append(dict(own_actions=list(path),joint_probability=probability,
                               fen_after_last_own_action=board.fen(),terminal=board.is_game_over()))
        save(Path(cfg.run_dir)/'leaf_paths.json',leaves)
        tree_metadata.update(forecast_nodes=sum(not n['terminal'] for n in trees[0]['nodes']),
            expanded_first_actions=len(trees[0]['nodes'][0]['expand']),leaf_paths=len(leaves),
            joint_probability_sum=sum(dist.values()),unexpanded_paths=0)
        save(Path(cfg.run_dir)/'tree_ready.json',dict(**tree_metadata,saved_at=time.time(),
             next_stage=f'{cfg.rollout_repeats} rollouts of {cfg.rollout_depth or cfg.depth} own action(s)'))
        print('FULL_TREE_READY_BEFORE_SAMPLING '+json.dumps(tree_metadata),flush=True)
    try:
        trees,samples,conditional=await run_experiment(client,cfg,[CASE],on_tree_frozen=save_ready_tree)
        rows=evaluate(trees,samples); crows=evaluate_conditional(trees,conditional)
        save(Path(cfg.run_dir)/'metrics.json',rows)
        save(Path(cfg.run_dir)/'conditional_metrics.json',crows)
        if args.full_tree:
            assert all(row['covered'] for row in rows), 'Full tree did not cover every legal sample'
        summary=summarize(trees,samples,conditional,rows,crows,cfg)
        summary['backend']=client.request_identity
        summary['setting']=client.actor_description
        if args.full_tree:
            summary['full_tree']=tree_metadata
        summary['wall_seconds']=time.time()-start
        records=[json.loads(p.read_text()) for p in (Path(cfg.run_dir)/'calls').glob('*.json')]
        forecasts=[r for r in records if r['meta']['kind']=='prediction']
        actors=[r for r in records if r['meta']['kind']!='prediction']
        assert max(r['started']+r['elapsed'] for r in forecasts)<=min(r['started'] for r in actors)
        assert all('probabilities' not in r['request']['input'] for r in actors)
        summary['prediction_frozen_before_sampling']=True
        save(Path(cfg.run_dir)/'summary.json',summary)
        print(json.dumps(summary,indent=2),flush=True)
    finally:
        await client.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base-url',default='http://127.0.0.1:8000/v1')
    parser.add_argument('--model-meta',required=True)
    parser.add_argument('--run-dir',required=True)
    parser.add_argument('--full-tree',action='store_true',help='Expand all first actions; retain six rollouts, no extra node resets')
    parser.add_argument('--depth',type=int,choices=(1,2),default=2)
    parser.add_argument('--rollout-depth',type=int,choices=(1,2),default=None)
    parser.add_argument('--rollout-repeats',type=int,default=6)
    asyncio.run(main(parser.parse_args()))
