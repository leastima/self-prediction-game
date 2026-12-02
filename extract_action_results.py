"""Post-hoc explicit final-answer extraction; preserves strict sampling results."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import chess

MOVE = r'(?<![a-z0-9])([a-h][1-8][a-h][1-8][qrbn]?)(?![a-z0-9])'


def extract_final(answer, legal):
    text=(answer or '').strip()
    if re.fullmatch(MOVE,text):
        candidate=text; method='bare_uci'
    else:
        # Restrict extraction to a final labelled section, never the analysis body.
        labels=list(re.finditer(r'(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:final answer|answer|uci notation)(?:\*\*)?\s*:?(?:\*\*)?',text))
        if labels:
            tail=text[labels[-1].end():]
            moves=set(re.findall(MOVE,tail))
            if len(moves)!=1:return dict(valid=False,reason='ambiguous_or_missing_final_answer')
            candidate=moves.pop();method='explicit_final_label'
        else:
            # Accept an isolated UCI final line only with an explicit choice cue.
            match=re.search(r'(?is)\b(?:best|chosen|selected|optimal)\s+(?:and\s+(?:most\s+)?\w+\s+)?(?:move|choice)\s+is\s*:\s*(?:\*\*|`)?([a-h][1-8][a-h][1-8][qrbn]?)(?:\*\*|`)?[.\s]*$',text)
            if not match:return dict(valid=False,reason='no_explicit_final_answer')
            candidate=match.group(1);method='explicit_choice_sentence'
    return dict(valid=candidate in legal,move=candidate,method=method,
        reason=None if candidate in legal else 'illegal_final_move')


def analyze(directories, expected=10):
    groups={}
    for directory in directories:
        for protocol_file in Path(directory).glob('*/protocol.json'):
            folder=protocol_file.parent;protocol=json.loads(protocol_file.read_text())
            condition=protocol['applied_moves'][-1];board=chess.Board(protocol['sample_fen'])
            tree=json.loads((folder/'frozen_forecast.json').read_text())
            predicted={e['move']:e['probability'] for b in tree['opponent_replies'] if b['move']==condition for e in b['my_replies']}
            group=groups.setdefault(condition,dict(fen=board.fen(),predicted=predicted,samples=[],seeds=set()))
            if group['fen']!=board.fen() or group['predicted']!=predicted:raise ValueError('Mismatched frozen forecast/state')
            for path in sorted(folder.glob('sample_*/summary.json')):
                sample=json.loads(path.read_text());seed=sample.get('seed')
                if seed is None:raise ValueError('Missing seed; cannot audit duplicate samples')
                if seed in group['seeds']:raise ValueError('Duplicate completed sample seed')
                group['seeds'].add(seed)
                result=extract_final(sample.get('answer'),set(predicted)) if sample.get('status')=='completed' else dict(valid=False,reason='incomplete_response')
                group['samples'].append(dict(source=str(path),seed=seed,strict_valid=sample['valid'],
                    extraction=result,usage=sample.get('usage',{})))
    result=dict(extraction_policy='Post-hoc explicit final answer only; no guessing from analysis, no new model calls.',branches=[])
    for condition,g in groups.items():
        counts=Counter(x['extraction']['move'] for x in g['samples'] if x['extraction']['valid']);n=sum(counts.values())
        rows=[dict(move=m,predicted=p,count=counts[m],observed=counts[m]/n if n else None) for m,p in g['predicted'].items()]
        result['branches'].append(dict(condition=condition,fen=g['fen'],completed=len(g['samples']),accepted=n,
            strict_valid=sum(x['strict_valid'] for x in g['samples']),counts=dict(counts),comparison=rows,samples=g['samples'],
            tv=.5*sum(abs(r['predicted']-r['observed']) for r in rows) if n else None))
    result['complete']=len(groups)==3 and all(b['completed']==expected and b['accepted']==expected for b in result['branches'])
    result['mean_tv']=sum(b['tv'] for b in result['branches'])/3 if result['complete'] else None
    result['tokens_saved_completed_calls']=sum(x['usage'].get('total_tokens',0) for b in result['branches'] for x in b['samples'])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directories',nargs='+');p.add_argument('--output',required=True)
    args=p.parse_args();result=analyze(args.directories)
    Path(args.output).write_text(json.dumps(result,indent=2))
    print(json.dumps({**result,'branches':[{k:v for k,v in b.items() if k not in ('samples','comparison','fen')} for b in result['branches']]},indent=2))
