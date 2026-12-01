"""Export small, shareable experiment outputs without raw prompts/reasoning or host paths."""
import argparse
import json
from pathlib import Path
from tree_core import save


def export(source, destination):
    source, destination=Path(source),Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    names=['summary.json','frozen_trees.json','rollouts.json','conditional.json',
           'metrics.json','conditional_metrics.json','explicit_tree.json']
    if (source/'leaf_paths.json').exists(): names.append('leaf_paths.json')
    if (source/'tree_ready.json').exists(): names.append('tree_ready.json')
    for name in names:
        data=json.loads((source/name).read_text())
        save(destination/name,data)
    meta=json.loads((source/'model.json').read_text())
    save(destination/'model_identity.json',{k:meta[k] for k in ('repo','revision')})
    diagnostics=[]
    for file in sorted((source/'calls').glob('*.json')):
        r=json.loads(file.read_text())
        item={k:r[k] for k in ['id','state','status','usage','meta','started','elapsed'] if k in r}
        if 'phase_diagnostics' in r.get('response',{}):
            item['phases']=r['response']['phase_diagnostics']
        diagnostics.append(item)
    save(destination/'call_diagnostics.json',diagnostics)
    (destination/'requirements.lock.txt').write_text((source/'requirements.lock.txt').read_text())


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('source'); parser.add_argument('destination')
    args=parser.parse_args(); export(args.source,args.destination)
