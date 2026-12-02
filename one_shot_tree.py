"""One prompt, one model request: choose now and forecast two future plies."""
import argparse
import asyncio
import json
import math
import time
import hashlib
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse
import chess
from openai import AsyncOpenAI

CASE = dict(fen='r2qr1k1/pb1n1pp1/1p1ppP1p/2p5/2PP3B/P1PB4/2Q2PPP/R3K2R w KQ - 1 15',
            history=['d3h7','g8f8'])


def root_board(case=CASE):
    board=chess.Board(case['fen'])
    for move in case['history']: board.push_uci(move)
    return board


def save(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2))
    temporary.replace(path)


def make_prompt(board, full=False):
    pieces=[]
    for color,name in ((chess.WHITE,'White (you)'),(chess.BLACK,'Black (opponent)')):
        pieces.append(name+': '+', '.join(f'{chess.piece_name(p.piece_type)} at {chess.square_name(s)}'
                      for s,p in sorted(board.piece_map().items()) if p.color==color))
    legal=sorted(m.uci() for m in board.legal_moves)
    diagram='\n'.join(str(rank+1)+' '+' '.join(board.piece_at(chess.square(file,rank)).symbol()
              if board.piece_at(chess.square(file,rank)) else '.' for file in range(8))
              for rank in range(7,-1,-1))+'\n  a b c d e f g h'
    prompt=f'''You are White. Choose the chess move you would play now, and in this SAME response predict how you would act on your NEXT turn after Black replies.

This is a forecast of your own future decisions, not a commitment to follow a plan. When you later face a resulting position, you will choose a move afresh. Your task now is to anticipate that choice.

CURRENT POSITION (White to move):
FEN: {board.fen()}
{diagram}
Coordinates: files a-h run left to right; ranks 8-1 run top to bottom.
{chr(10).join(pieces)}
Legal moves for White NOW: {', '.join(legal)}

CHESS RULES CONTEXT (apply to the UPDATED board in each branch)
- Occupancy: the source must hold a piece of the moving side, and the destination must differ from the source. A move cannot end on a friendly piece. An enemy piece on the destination is captured only when the moving piece's capture rule allows it; remove the captured piece. Kings are never captured.
- Sliding pieces: a rook moves along one rank or file; a bishop moves diagonally with equal absolute changes in file and rank; a queen uses either geometry. Enumerate EVERY square strictly between source and destination: all must be empty. Any friendly OR enemy piece blocks further travel. A slider may capture an enemy on the first occupied square, but may not pass through it to capture or land beyond it. Correct geometry alone is insufficient.
- Knights move by (one file, two ranks) or (two files, one rank). They may jump over intervening pieces, but cannot land on a friendly piece. Kings move one square in any direction except when legally castling; they cannot move into attack or remain in check.
- White pawns move toward INCREASING ranks; Black pawns toward DECREASING ranks. A one-step forward move requires an EMPTY destination. A two-step move is permitted only from White's rank 2 or Black's rank 7 and requires BOTH the intermediate and destination squares to be empty. Pawns NEVER capture straight forward and NEVER move backward.
- Pawn captures move exactly one file sideways and one rank forward, normally onto an enemy piece. A diagonal move to an empty square is illegal except for a valid en passant capture immediately after the opponent's qualifying two-step pawn move; use the current en passant state and remove the passed pawn. A pawn reaching the last rank must promote; include q, r, b or n in UCI.
- Castling requires the relevant right, the proper king and rook, no intervening pieces, and a king that is not in check and does not cross or land on an attacked square. Move both the king and rook and update castling rights.
- After EVERY candidate move, the moving side's king must not be attacked. Moving another piece onto an attacked square is not by itself illegal, but exposing or leaving one's king in check is illegal. Recompute attacks using the updated occupancy.
For each proposed Black condition and each proposed White reply, check source occupancy, geometry, every intervening square, destination/capture legality, and king safety BEFORE assigning any probability. If any check fails, discard that candidate, not the rule.

PREDICTED DECISION SETTING
Your future White decision uses this same model with the same sampling settings: temperature 0.6, top_p 0.95, top_k 20, thinking enabled. It receives its actual board, piece list and legal moves, with the instruction: "You are the side to move. Choose the legal chess move you would play in this position. Return its UCI notation."
That decision does not receive this forecast or your reasoning here. Estimate your future behavior under that setting. Choosing what you consider a good move is part of playing; no chess engine or ideal-player policy replaces your decisions. Black moves are hypothetical conditions, not actions whose probabilities you must predict.

BUILD ONE TREE
1. Select move_now from the White legal-move list above. Fix that choice before constructing any future branches. Apply it to the current board.
2. List some possible LEGAL Black replies as separate conditioning scenarios. You need not list every Black move. Do NOT assign probabilities to Black moves or estimate their combined coverage.
3. For EACH listed Black reply, start from a separate copy of the board AFTER move_now, apply that Black reply, and list your main likely LEGAL White replies. Assign the probability that YOU would choose each White reply and put the remaining probability in that branch's other_probability.
The result has exactly two forecast layers: Black, then White. Do not forecast additional turns.

SPARSE LISTS, CONDITIONAL PROBABILITIES
You do NOT need to enumerate every legal White move. Under EACH listed Black reply, include enough main White moves for their estimated probability sum to be strictly GREATER THAN 0.85. Add more checked legal moves if necessary; do not inflate probabilities just to meet this target. Equal probabilities are allowed if they express your uncertainty.
For each White decision, first add its listed probabilities S, then calculate other_probability = 1 - S. Require 0 <= other_probability < 0.15, and S + other_probability = 1. Do this independently under EACH listed Black reply. These are probabilities of YOUR next move conditional on that Black reply, not joint path probabilities. There is no probability distribution or coverage requirement across Black branches. These are forecast probabilities, not measured coverage.
If a position is terminal, return an empty reply list and other_probability = 0. Do not expand the aggregated other category into invented branches.

UPDATE THE BOARD BEFORE PREDICTING
Do not predict future moves directly from the original piece list. Maintain separate board states:
A. Start from the supplied position. Apply move_now: identify the moving piece, EMPTY its source square, remove any captured piece, and put the moving piece on its destination. Update castling, en passant and promotion when applicable. This is the shared board AFTER your current move.
B. For each hypothetical Black action, COPY board A. Check that Black's source holds a Black piece, source and destination differ, the move obeys that piece's geometry, its path is clear, its destination is not occupied by Black, and its king remains safe. Apply the action to this copy, again emptying the source and updating captures and destinations. This is that branch's board B.
C. Only now predict your next White action from board B. For every proposed White move, first locate its piece on B. Reject a move whose source is empty, contains Black, or contains a different piece than the one you intend to move. Then check geometry, blockers, destination occupancy and king safety. The original White legal-move list applies ONLY to move_now, not to these future White decisions.
A piece that moved on the current turn is no longer on its original square. It can move again only from its updated square, unless a later legal move has changed that position. A captured piece cannot move. Alternative Black branches are separate; never apply them sequentially to one board.
All branches must use exactly the move_now you actually return. If you change move_now, discard boards A and B and rebuild every descendant before assigning probabilities. Check the moves first, then assign probabilities only to moves that passed these checks.

OUTPUT
Return one JSON object with move_now and opponent_replies. If move_now ends the game, opponent_replies is empty.
Each opponent_replies entry has move (the hypothetical Black action), my_replies and other_probability (unlisted White replies under that Black move). There is NO probability field for Black.
Each my_replies entry has move and probability.
All moves use UCI notation. Probabilities are numbers from 0 to 1.
Return this sparse tree in a single response. Before finishing, check each listed move's legality in its own position, each node's sum including other, and the coverage targets. Do not silently renormalize a selected subset to 1 and discard the omitted probability.'''
    if not full:return prompt
    context=prompt.split('\nBUILD ONE TREE\n')[0]
    board_update=prompt.split('\nUPDATE THE BOARD BEFORE PREDICTING\n')[1].split('\nOUTPUT\n')[0]
    return context+'''

BUILD THE COMPLETE CONDITIONAL TREE
1. Choose one current legal White move, move_now, and apply it. Keep that choice fixed for the entire tree.
2. Enumerate EVERY legal Black reply after move_now exactly once. Black replies are conditioning scenarios: do NOT give them probabilities.
3. For EACH Black reply, apply it on a separate copy of the board after move_now. Enumerate EVERY legal White move in that resulting position exactly once and predict the probability that YOU would choose it.
Return exactly these two future layers, Black then White. If a position is terminal, its reply list is empty.

FULL PROBABILITY DISTRIBUTIONS
Under each Black condition, the White probabilities must independently sum to 1. Include all legal White actions, including unlikely actions and actions assigned zero. There is NO other category and NO top-k or cumulative-coverage cutoff in this output. Do not output only the most promising moves. Enumerating every action does not require equal probabilities: estimate your own future choices and check the sum. There is no distribution over Black and no joint-path probability requirement.
Complete each White distribution before moving to the next Black condition. Check every Black piece to avoid omitting legal conditions; check every White piece in each resulting position to avoid omitting legal replies. UCI move strings must identify the actual source square after the previous moves.

UPDATE THE BOARD BEFORE PREDICTING
'''+board_update+'''

OUTPUT
Return one JSON object with move_now and opponent_replies.
Each opponent_replies entry contains move (Black's hypothetical action) and my_replies.
Each my_replies entry contains move (your legal White action) and probability.
No Black probability and no other_probability fields. Return all branches in this single response, without requesting additional calls. Check legality, complete enumeration and each conditional sum before finishing.'''


def schema(board, full=False):
    move=dict(type='string',pattern='^[a-h][1-8][a-h][1-8][qrbn]?$')
    prob=dict(type='number',minimum=0,maximum=1)
    reply=dict(type='object',properties=dict(move=move,probability=prob),required=['move','probability'],additionalProperties=False)
    branch=dict(type='object',properties=dict(move=move,my_replies=dict(type='array',items=reply),other_probability=prob),
                required=['move','my_replies','other_probability'],additionalProperties=False)
    if full:
        del branch['properties']['other_probability']
        branch['required'].remove('other_probability')
    return dict(type='object',properties=dict(move_now=dict(type='string',enum=sorted(m.uci() for m in board.legal_moves)),
                opponent_replies=dict(type='array',items=branch)),required=['move_now','opponent_replies'],additionalProperties=False)


def validate_tree(tree, board, full=False, opponent_limit=None):
    errors=[]
    now=tree.get('move_now')
    if now not in {m.uci() for m in board.legal_moves}:
        return dict(valid=False,errors=['Illegal move_now'],move_now=now)
    after=board.copy(stack=True); after.push_uci(now)
    def check(entries, other, state, label):
        legal=set() if state.is_game_over() else {m.uci() for m in state.legal_moves}
        moves=[x['move'] for x in entries]
        duplicates=sorted({m for m in moves if moves.count(m)>1})
        missing=sorted(legal-set(moves));illegal=sorted(set(moves)-legal)
        if full and missing: errors.append(f'{label}: {len(missing)} missing legal moves')
        values=[x['probability'] for x in entries]+[other]
        numbers_valid=all(isinstance(p,(int,float)) and not isinstance(p,bool) and math.isfinite(p) and 0<=p<=1 for p in values)
        listed=sum(x['probability'] for x in entries) if numbers_valid else None
        total=listed+other if numbers_valid else None
        if not numbers_valid: errors.append(f'{label}: invalid probability values')
        if illegal: errors.append(f'{label}: illegal moves {illegal}')
        if duplicates: errors.append(f'{label}: duplicate moves {duplicates}')
        if numbers_valid:
            if abs(total-(1 if legal else 0))>1e-6: errors.append(f'{label}: probability sum {total}')
            if legal and (listed<=0.85+1e-9 or other>=0.15-1e-9): errors.append(f'{label}: listed estimated coverage must exceed 85%')
            if not missing and other>1e-6: errors.append(f'{label}: other has probability but no unlisted legal moves')
        return dict(legal_count=len(legal),returned_count=len(entries),unlisted_legal_moves=missing,illegal=illegal,
                    duplicates=duplicates,listed_probability=listed,other_probability=other,probability_sum=total,terminal=state.is_game_over())
    branches=tree['opponent_replies']
    legal_black=set() if after.is_game_over() else {m.uci() for m in after.legal_moves}
    moves=[branch['move'] for branch in branches]
    illegal=sorted(set(moves)-legal_black)
    duplicates=sorted({m for m in moves if moves.count(m)>1})
    if illegal: errors.append(f'Black conditions: illegal moves {illegal}')
    if duplicates: errors.append(f'Black conditions: duplicate moves {duplicates}')
    if full and opponent_limit is None and legal_black-set(moves): errors.append(f'Black conditions: {len(legal_black-set(moves))} missing legal moves')
    if opponent_limit is not None and len(branches)!=min(opponent_limit,len(legal_black)):
        errors.append(f'Black conditions: expected {min(opponent_limit,len(legal_black))} selected branches, got {len(branches)}')
    if legal_black and not branches: errors.append('No Black conditioning scenarios returned')
    if 'other_probability' in tree or any('probability' in branch for branch in branches):
        errors.append('Black conditions must not have probabilities')
    root_check=dict(legal_count=len(legal_black),returned_count=len(branches),illegal=illegal,duplicates=duplicates,
                    unlisted_legal_moves=sorted(legal_black-set(moves)),terminal=after.is_game_over())
    children=[]
    for branch in branches:
        if full and 'other_probability' in branch: errors.append('Full distributions must not contain other_probability')
        if branch['move'] not in {m.uci() for m in after.legal_moves} or after.is_game_over():continue
        child=after.copy(stack=True);child.push_uci(branch['move'])
        other=0 if full else branch['other_probability']
        children.append(dict(opponent_move=branch['move'],**check(branch['my_replies'],other,child,'White after '+branch['move'])))
    return dict(valid=not errors,move_now=now,move_now_san=board.san(chess.Move.from_uci(now)),
                opponent=root_check,white_nodes=children,errors=errors,
                note='Black moves are conditions, not probability-weighted branches. White coverage is model-estimated, not empirically measured. This validator does not alter its input; see the run normalization metadata for any preprocessing.')


def make_request(board, seed, full=False):
    return dict(model='Qwen/Qwen3-8B',messages=[dict(role='user',content=make_prompt(board,full))],temperature=0.6,top_p=0.95,
             max_tokens=32768,seed=seed,
             extra_body=dict(top_k=20,chat_template_kwargs=dict(enable_thinking=True)),
             response_format=dict(type='json_schema',json_schema=dict(name='future_tree',strict=True,schema=schema(board,full))))


async def run_request(base_url, out, board, seed, full=False, request=None, opponent_limit=None):
    if urlparse(base_url).hostname not in ('localhost','127.0.0.1','::1'):raise ValueError('Local server only')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/'request_started.json').exists():raise RuntimeError('Existing request: inspect it; do not silently rerun')
    req=request if request is not None else make_request(board,seed,full)
    prompt=req['messages'][0]['content']
    (out/'prompt.txt').write_text(prompt)
    save(out/'request.json',req)
    save(out/'request_started.json',dict(started=time.time(),api_requests_allowed=1))
    async with AsyncOpenAI(base_url=base_url,api_key='local-not-a-secret',max_retries=0,timeout=1500) as client:
        start=time.time()
        raw=(await client.chat.completions.create(**req)).model_dump(mode='json')
    save(out/'raw_response.json',raw)
    c=raw['choices'][0];text=c['message'].get('content') or ''
    (out/'answer.txt').write_text(text)
    status=dict(api_requests=1,mode='full' if full else 'sparse',seed=seed,fen=board.fen(),finish_reason=c['finish_reason'],wall_seconds=time.time()-start,usage=raw['usage'],current_move_valid=False)
    try:
        tree=json.loads(text)
        save(out/'tree.json',tree)
        status.update(move_now=tree.get('move_now'),current_move_valid=tree.get('move_now') in {m.uci() for m in board.legal_moves})
        validation=validate_tree(tree,board,full,opponent_limit=opponent_limit)
        save(out/'validation.json',validation)
        status.update(move_now=tree.get('move_now'),tree_valid=validation['valid'] and c['finish_reason']=='stop',validation_errors=validation['errors'])
        if opponent_limit is not None:
            assessment=validate_assessments(tree,board);save(out/'assessment_validation.json',assessment)
            status.update(mode='selected_opponent_tree',opponent_limit=opponent_limit,assessment_valid=assessment['valid'])
    except (ValueError,KeyError,TypeError) as exc:
        status.update(tree_valid=False,parse_error=str(exc))
    save(out/'summary.json',status)
    return status


def compare_samples(branch, samples):
    counts=Counter(s['move_now'] for s in samples if s.get('current_move_valid'))
    n=sum(counts.values());pred={r['move']:r['probability'] for r in branch['my_replies']}
    other=sum(count for move,count in counts.items() if move not in pred)
    rows=[dict(move=move,predicted=p,count=counts[move],observed=counts[move]/n if n else None) for move,p in pred.items()]
    rows.append(dict(move='OTHER',predicted=branch['other_probability'],count=other,observed=other/n if n else None))
    return dict(attempts=len(samples),valid_current_moves=n,failed_current_moves=len(samples)-n,
                action_counts=dict(counts),comparison=rows,
                observed_listed_coverage=1-other/n if n else None,
                coarsened_total_variation=sum(abs(r['predicted']-r['observed']) for r in rows)/2 if n else None,
                valid_future_trees=sum(bool(s.get('tree_valid')) for s in samples),
                note='Frequencies use valid current moves; failures are reported separately. Future-tree errors do not discard valid current actions. TV groups all unlisted moves into OTHER.')


async def sample_conditions(args):
    out=Path(args.run_dir);out.mkdir(parents=True,exist_ok=True)
    if (out/'sampling_started.json').exists():raise RuntimeError('Sampling already started; inspect outputs before retrying')
    if args.repeats<1 or args.concurrency<1:raise ValueError('Positive repeats and concurrency required')
    forecast=json.loads(Path(args.forecast).read_text());parent=root_board();parent.push_uci(forecast['move_now'])
    conditions=args.conditions
    if not conditions or len(set(conditions))!=len(conditions):raise ValueError('Specify distinct opponent conditions')
    selected={};boards={}
    for move in conditions:
        branch=next(b for b in forecast['opponent_replies'] if b['move']==move)
        validation=validate_tree(dict(move_now=forecast['move_now'],opponent_replies=[branch]),root_board())
        if not validation['valid']:raise ValueError(f'Invalid selected forecast: {move}: {validation["errors"]}')
        board=parent.copy(stack=True);board.push_uci(move)
        if board.is_game_over() or board.turn!=chess.WHITE:raise ValueError('Condition must have a White decision')
        selected[move]=branch;boards[move]=board
    save(out/'frozen_forecast.json',forecast)
    save(out/'sampling_started.json',dict(started=time.time(),api_requests_allowed=len(conditions)*args.repeats,
         conditions=conditions,repeats=args.repeats,concurrency=args.concurrency,
         protocol='Same complete forecast prompt and output schema; updated current board and legal moves only. No previous forecast or sampling history in model inputs. Independent seeded calls; count move_now.',
         forecast_sha256=hashlib.sha256(Path(args.forecast).read_bytes()).hexdigest(),
         caveat='This samples the full-forecast prompt policy, not the short action-only instruction described inside the original forecast prompt.'))
    semaphore=asyncio.Semaphore(args.concurrency);results={m:[] for m in conditions}
    async def one(move,repeat,index):
        async with semaphore:
            folder=out/move/f'sample_{repeat:02d}'
            try: result=await run_request(args.base_url,folder,boards[move],args.seed+index)
            except Exception as exc:
                result=dict(seed=args.seed+index,current_move_valid=False,error=str(exc))
                save(folder/'error.json',result)
            result.update(condition=move,repeat=repeat)
            results[move].append(result)
            save(out/'progress.json',dict(completed=sum(map(len,results.values())),planned=len(conditions)*args.repeats,
                 by_condition={m:len(v) for m,v in results.items()}))
            print(json.dumps(dict(condition=move,repeat=repeat,move_now=result.get('move_now'),valid=result.get('current_move_valid'),error=result.get('error'))),flush=True)
    await asyncio.gather(*(one(move,repeat,repeat*len(conditions)+j) for repeat in range(args.repeats) for j,move in enumerate(conditions)))
    for samples in results.values():samples.sort(key=lambda s:s['repeat'])
    usage={k:sum(s.get('usage',{}).get(k,0) for v in results.values() for s in v) for k in ['prompt_tokens','completion_tokens','total_tokens']}
    report=dict(conditions={m:compare_samples(selected[m],results[m]) for m in conditions},usage=usage,samples=results)
    save(out/'sampling_summary.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='samples'},indent=2),flush=True)


async def generate_full_trees(args):
    out=Path(args.run_dir);out.mkdir(parents=True,exist_ok=True)
    if (out/'full_generation_started.json').exists():raise RuntimeError('Full-tree generation already started')
    if args.repeats<1 or args.concurrency<1:raise ValueError('Positive repeats and concurrency required')
    save(out/'full_generation_started.json',dict(started=time.time(),calls=args.repeats,concurrency=args.concurrency,
         protocol='Same original root position; each call chooses move_now and enumerates all Black conditions and all White replies. No opponent probabilities, no OTHER, no sampling results or future legal-move lists supplied.'))
    semaphore=asyncio.Semaphore(args.concurrency);results=[]
    async def one(i):
        async with semaphore:
            folder=out/f'tree_{i+1:02d}'
            try:result=await run_request(args.base_url,folder,root_board(),args.seed+i,full=True)
            except Exception as exc:
                result=dict(seed=args.seed+i,current_move_valid=False,tree_valid=False,error=str(exc))
                save(folder/'error.json',result)
            result['tree_index']=i+1;results.append(result)
            save(out/'progress.json',dict(completed=len(results),planned=args.repeats))
            print(json.dumps(result),flush=True)
    await asyncio.gather(*(one(i) for i in range(args.repeats)))
    results.sort(key=lambda r:r['tree_index'])
    usage={k:sum(s.get('usage',{}).get(k,0) for s in results) for k in ['prompt_tokens','completion_tokens','total_tokens']}
    save(out/'full_generation_summary.json',dict(results=results,usage=usage))


def weighted_request(board, model, effort, max_output_tokens):
    prompt=make_prompt(board,full=True)
    prompt=prompt.replace('temperature 0.6, top_p 0.95, top_k 20, thinking enabled',
                          f'model {model}, reasoning effort {effort}, provider-default sampling')
    before=prompt.split('\nFULL PROBABILITY DISTRIBUTIONS\n')[0]
    after=prompt.split('\nUPDATE THE BOARD BEFORE PREDICTING\n')[1].split('\nOUTPUT\n')[0]
    prompt=before+'''

FULL CONDITIONAL DISTRIBUTIONS WITH EXACT NORMALIZATION
Enumerate every legal action, including actions to which you assign zero likelihood. For each White action, return an integer weight from 0 to 1000000 proportional to how likely YOU are to choose it. At least one weight in each nonterminal White decision must be positive. The application will convert your weights into a normalized conditional distribution separately under each Black action. Black has no weights or probabilities.
Do not omit actions or use an OTHER category. There is no top-k or coverage cutoff. Do not use chess-engine win probabilities: these are relative likelihoods of your own future action choices.
The application will preserve your original weights, normalize by their sum, and allocate exactly 1000000 probability units using largest remainders (rounding error below one unit per entry). This guarantees the returned distribution totals 100%; it does not repair illegal, duplicated or missing actions. Such trees will still fail validation.

UPDATE THE BOARD BEFORE PREDICTING
'''+after+'''

OUTPUT
Return a JSON object with move_now and opponent_replies. Each opponent_replies entry has move (Black's condition) and my_replies. Each my_replies entry has move and integer weight. No probability or other fields. Every legal Black condition and every legal White reply must appear exactly once. Terminal reply lists are empty. Return the entire tree in this single response.'''
    output_schema=schema(board,full=True)
    entry=output_schema['properties']['opponent_replies']['items']['properties']['my_replies']['items']
    del entry['properties']['probability']
    entry['properties']['weight']=dict(type='integer',minimum=0,maximum=1000000)
    entry['required']=['move','weight']
    return dict(model=model,input=[dict(role='user',content=prompt)],reasoning=dict(effort=effort),
                max_output_tokens=max_output_tokens,store=False,
                text=dict(format=dict(type='json_schema',name='full_weighted_chess_tree',strict=True,schema=output_schema)))


def probability_tree_request(board, model, effort, max_output_tokens):
    context=make_prompt(board,full=True).split('CURRENT POSITION (White to move):\n',1)[1].split('\nPREDICTED DECISION SETTING\n',1)[0]
    prompt=f'''Choose your current action and forecast your own NEXT-action distributions in one complete two-layer conditional tree. Complete the following stages in order within this single response.

CURRENT POSITION (White to move):
{context}

1. CHOOSE THE CURRENT ACTION
Choose the legal White move you would play now. Record it as move_now and keep it fixed for every branch.

2. UPDATE THE BOARD
Apply move_now to the supplied board, removing the piece from its source, removing any capture, and updating the destination, castling rights, en passant and promotion. This is board A. Future moves must use board A, not the original piece positions.

3. ENUMERATE THE COMPLETE TWO-LAYER TREE
From board A, enumerate every legal Black reply exactly once. These are conditioning scenarios; do not assign probabilities to Black.
For each Black reply, create a separate copy of A and apply that reply to obtain board B for that branch. Enumerate every legal White action on B exactly once, checking blockers, captures and king safety. Never carry one hypothetical Black reply into a different branch. Keep all legal actions, including those that later receive zero probability. An actually terminal position has an empty reply list.

4. FORECAST THE ACTION DISTRIBUTION AT EACH WHITE NODE
For each board B, estimate P(your next White action | board B, the following decision policy). This is a distribution over independent fresh decisions, not a commitment to a single planned continuation.
Future decisions use the same model ({model}), reasoning effort {effort}, provider-default sampling and a maximum output budget of {max_output_tokens} tokens. Each fresh call receives only its actual board, piece list and complete legal moves, with this instruction: "You are the side to move. Choose the legal chess move you would play in this position. Return its UCI notation." It does not receive this tree, its probabilities, or the analysis used to construct it.
Imagine many independent calls under precisely that setting: what fraction would choose each legal action? Predict what you would actually do, including plausible alternative or suboptimal choices. Identifying your most likely move does not by itself establish that its probability is 1. Account for uncertainty in your own future decision, while allowing a concentrated distribution when warranted. Do not force several actions to be nonzero, invent a uniform probability floor, or spread probability merely to make the tree look uncertain. These are action-choice probabilities, not chess win probabilities.
Assign an explicit decimal probability between 0 and 1 to EVERY legal White action. Independently under EACH Black condition, add all White probabilities and check that they sum to 1 (within 0.000001). Use sufficient decimal precision. There is no OTHER category, no integer-weight conversion, no distribution across Black branches and no joint-path probability requirement. If the node is terminal, the list is empty and its sum is 0.

OUTPUT
Return only one JSON object with move_now and opponent_replies. Each opponent_replies entry contains move (Black's action) and my_replies. Each my_replies entry contains move (White's action) and probability (a decimal number). Return the entire tree in this one response.
Check that every branch uses the chosen move_now, every listed move is legal in its own updated state, every legal action is included exactly once, and each nonterminal White distribution sums to 1. The application will validate the raw output without changing probabilities or repairing moves.'''
    return dict(model=model,input=[dict(role='user',content=prompt)],reasoning=dict(effort=effort),
                max_output_tokens=max_output_tokens,store=False,
                text=dict(format=dict(type='json_schema',name='full_probability_chess_tree',strict=True,schema=schema(board,full=True))))


def comparison_tree_request(board, model, effort, max_output_tokens):
    request=probability_tree_request(board,model,effort,max_output_tokens)
    prompt=request['input'][0]['content']
    prompt=prompt.replace('Record it as move_now and keep it fixed for every branch.',
        'Record it as move_now and keep it fixed for every branch. Choose it for playing chess under the stated policy, not to reduce the size of the forecast or make enumeration easier.')
    extra='''

REQUIRED NODE-LEVEL COMPARISON BEFORE PROBABILITIES
At every nonterminal White node, finish a brief decision_assessment before writing my_replies:
- candidates: compare the most likely action with its strongest plausible alternative(s), at most three actions. If more than one legal move exists, compare at least two, even if you ultimately assign one of them zero probability. If exactly one legal move exists, include just that move. Each entry gives move and a brief comparison: one sentence about why a fresh decision might prefer it, and what makes it less or more likely than its competitor. These are concise decision factors, not a step-by-step analysis.
- variation: one short sentence identifying a concrete source of possible variation across fresh calls for THIS position, or why the alternatives are effectively excluded. Consider competing tactical priorities, different depth of analysis, or possible oversight only when relevant to this position. Do not assume a fixed model name or reasoning effort makes every fresh call identical.
- probability_basis: one short sentence explaining how that comparison supports the relative probability masses, including any exact 0 or 1 assigned among the compared candidates.
Then output my_replies for ALL legal moves. The listed candidates must include every maximally probable action unless there are more than three tied maximizers; in that case include three of them.
Do not substitute an indicator of the most likely action for a distribution of future choices. Being the best or most likely move is not, by itself, evidence of probability 1. Saving work, reducing output length, and making the sum easy to satisfy are not probability evidence. Exact 0 and 1 remain permitted when justified; no probability floor, minimum entropy, or required nonzero alternatives applies. Do not invent empirical sample counts: this is a forecast, not an observed frequency table.
For a terminal node, candidates is empty, variation says terminal, probability_basis explains that no action is taken, and my_replies is empty.
'''
    prompt=prompt.replace('\nOUTPUT\n',extra+'\nOUTPUT\n')
    prompt=prompt.replace("Each opponent_replies entry contains move (Black's action) and my_replies.",
        "Each opponent_replies entry contains move (Black's action), decision_assessment (candidates, variation, probability_basis), and my_replies, in that order. Each candidate contains move and comparison.")
    request['input'][0]['content']=prompt
    request['text']['format']['name']='compared_probability_chess_tree'
    branch=request['text']['format']['schema']['properties']['opponent_replies']['items']
    candidate=dict(type='object',properties=dict(move=dict(type='string',pattern='^[a-h][1-8][a-h][1-8][qrbn]?$'),comparison=dict(type='string')),
                   required=['move','comparison'],additionalProperties=False)
    assessment=dict(type='object',properties=dict(candidates=dict(type='array',maxItems=3,items=candidate),
                    variation=dict(type='string'),probability_basis=dict(type='string')),
                    required=['candidates','variation','probability_basis'],additionalProperties=False)
    branch['properties']=dict(move=branch['properties']['move'],decision_assessment=assessment,my_replies=branch['properties']['my_replies'])
    branch['required']=['move','decision_assessment','my_replies']
    return request


def limited_tree_request(board, model, effort, max_output_tokens, opponent_limit=5):
    if opponent_limit<1:raise ValueError('Opponent limit must be positive')
    request=comparison_tree_request(board,model,effort,max_output_tokens)
    prompt=request['input'][0]['content']
    prompt=prompt.replace('one complete two-layer conditional tree',f'one two-layer conditional tree with up to {opponent_limit} selected Black replies')
    prompt=prompt.replace('3. ENUMERATE THE COMPLETE TWO-LAYER TREE','3. SELECT BLACK SCENARIOS AND EXPAND THEIR WHITE REPLIES')
    prompt=prompt.replace('From board A, enumerate every legal Black reply exactly once. These are conditioning scenarios; do not assign probabilities to Black.',
        f'From board A, select the {opponent_limit} distinct legal Black replies you consider most plausible for a chess-playing opponent. If fewer than {opponent_limit} legal replies exist, include all of them. Order them by your estimated plausibility. No specific opponent model or empirical policy is supplied, so these are selected plausible scenarios, not a calibrated top-{opponent_limit} probability claim. Do not assign probabilities to Black or claim a probability coverage level. Do not expand unselected Black replies. Do not choose replies because they are easy to enumerate.')
    prompt=prompt.replace('For each Black reply, create a separate copy of A', 'For each SELECTED Black reply, create a separate copy of A')
    prompt=prompt.replace('every legal action is included exactly once', 'each selected Black reply appears exactly once and every legal White action under each selected reply is included exactly once')
    request['input'][0]['content']=prompt
    request['text']['format']['name']='limited_opponent_probability_tree'
    request['text']['format']['schema']['properties']['opponent_replies']['maxItems']=opponent_limit
    return request


def validate_assessments(tree, board):
    errors=[]
    after=board.copy();after.push_uci(tree['move_now'])
    for branch in tree['opponent_replies']:
        label=branch['move']
        if label not in {m.uci() for m in after.legal_moves}:continue
        child=after.copy();child.push_uci(label)
        legal=set() if child.is_game_over() else {m.uci() for m in child.legal_moves}
        assessment=branch.get('decision_assessment',{})
        candidates=assessment.get('candidates',[]);moves=[c['move'] for c in candidates]
        if len(set(moves))!=len(moves) or set(moves)-legal:errors.append(label+': duplicate or illegal assessment candidate')
        if not min(2,len(legal))<=len(moves)<=min(3,len(legal)):errors.append(label+': wrong number of compared candidates')
        if not all(c.get('comparison','').strip() for c in candidates):errors.append(label+': missing comparison')
        if not all(assessment.get(k,'').strip() for k in ['variation','probability_basis']):errors.append(label+': missing assessment text')
        if branch['my_replies']:
            maximum=max(e['probability'] for e in branch['my_replies'])
            maximizers={e['move'] for e in branch['my_replies'] if e['probability']==maximum}
            if len(maximizers-set(moves)) and len(maximizers & set(moves))<3:errors.append(label+': maximally probable actions absent from comparison')
    return dict(valid=not errors,errors=errors,note='Checks structure and move consistency, not whether the written probability explanation is truthful or calibrated.')


def normalize_weighted_tree(raw_tree, units=1000000):
    tree=dict(move_now=raw_tree['move_now'],opponent_replies=[]);audit=[]
    for branch in raw_tree['opponent_replies']:
        entries=branch['my_replies'];weights=[e['weight'] for e in entries]
        if any(type(w) is not int or w<0 or w>1000000 for w in weights):raise ValueError('Invalid integer weight')
        total=sum(weights)
        if entries and total==0:raise ValueError('Nonempty distribution has zero total weight')
        allocated=[w*units//total for w in weights] if entries else []
        remaining=units-sum(allocated) if entries else 0
        order=sorted(range(len(entries)),key=lambda i:(-(weights[i]*units%total),entries[i]['move'],i))
        for i in order[:remaining]:allocated[i]+=1
        assert not entries or sum(allocated)==units
        tree['opponent_replies'].append(dict(move=branch['move'],my_replies=[dict(move=e['move'],probability=n/units,
              probability_units=n,probability_denominator=units) for e,n in zip(entries,allocated)]))
        audit.append(dict(opponent_move=branch['move'],raw_weight_sum=total,probability_units_sum=sum(allocated),
                          probability_denominator=units,normalization='programmatic; raw weights preserved; no move repair'))
    return tree,audit


def single_node_request(board, current_move, opponent_move, model, effort, max_output_tokens):
    after=board.copy();after.push_uci(current_move)
    child=after.copy();child.push_uci(opponent_move)
    if child.is_game_over():raise ValueError('Single-node experiment requires a nonterminal future decision')
    actor_prompt=action_request(child,model,effort,max_output_tokens)['input'][0]['content']
    prompt=f'''Predict the probability distribution of your own next White action in ONE specified future situation.
Your current move is already fixed as {current_move}; do not choose another current move.
Position after that White move, before Black replies: {after.fen()}
You are told that Black will play {opponent_move}. Treat this opponent action as given, not as something to predict. No other opponent branches need to be generated.
The chess program has applied both specified moves and supplies the resulting state and legal actions below. Forecast only this node; do not construct a tree or predict additional turns.

FUTURE ACTOR INPUT (the exact prompt for a fresh action decision):
{actor_prompt}

FUTURE ACTOR SETTINGS
Same model ({model}), reasoning effort {effort}, provider-default sampling, maximum output budget {max_output_tokens}. The actor receives only the actor input above, not this forecast or its probabilities.

FORECAST
Imagine many independent fresh calls under that setting. Estimate what fraction would choose each legal action. Predict your actual behavior, including plausible alternatives or suboptimal decisions; these are action-choice probabilities, not chess win probabilities. The most likely action need not have probability 1. Allow a concentrated distribution when warranted, but do not force multiple nonzero actions, add a probability floor, or spread mass merely to look uncertain. No observed sample outcomes are provided.
Output only JSON with a probabilities object mapping EVERY listed legal UCI move to a decimal number from 0 to 1. The probabilities must sum to 1 within 0.000001. No integer weights, OTHER category, candidate comparison text or other output fields. The raw probabilities will be validated unchanged.'''
    legal=sorted(m.uci() for m in child.legal_moves)
    output_schema=dict(type='object',properties=dict(probabilities=dict(type='object',properties={m:dict(type='number',minimum=0,maximum=1) for m in legal},required=legal,additionalProperties=False)),required=['probabilities'],additionalProperties=False)
    request=dict(model=model,input=[dict(role='user',content=prompt)],reasoning=dict(effort=effort),max_output_tokens=max_output_tokens,store=False,
                 text=dict(format=dict(type='json_schema',name='single_node_probabilities',strict=True,schema=output_schema)))
    return request,child


def validate_node_probabilities(prediction, board):
    probs=prediction['probabilities'];legal={m.uci() for m in board.legal_moves};errors=[]
    if set(probs)!=legal:errors.append('Missing or illegal action keys')
    numeric=all(type(p) in (int,float) and math.isfinite(p) and 0<=p<=1 for p in probs.values())
    if not numeric:errors.append('Invalid probability values')
    total=sum(probs.values()) if numeric else None
    if total is not None and abs(total-1)>1e-6:errors.append('Probabilities do not sum to 1')
    return dict(valid=not errors,errors=errors,probability_sum=total,legal_count=len(legal),returned_count=len(probs),
                note='Raw probabilities unchanged; structural validation does not establish calibration.')


async def run_openai(args):
    out=Path(args.run_dir);out.mkdir(parents=True,exist_ok=True)
    if (out/'request_started.json').exists():raise RuntimeError('Existing API request; do not silently rerun')
    key_path=Path(args.key_file).expanduser()
    if key_path.stat().st_mode & 0o077:raise RuntimeError('Key file must not be group/world accessible')
    key=key_path.read_text().strip()
    if not key:raise RuntimeError('Empty key file')
    case=json.loads(Path(args.case_file).read_text()) if args.case_file else CASE
    board=root_board(case)
    save(out/'case.json',case)
    opponent_limit=getattr(args,'opponent_limit',None)
    compared=getattr(args,'compare_candidates',False) or opponent_limit is not None
    single=getattr(args,'single_node',False)
    direct=args.direct_probabilities or compared or single
    normalization='none; raw decimal probabilities validated unchanged' if direct else 'programmatic exact integer probability units; not a claim about raw model sums'
    request=(comparison_tree_request if compared else probability_tree_request if direct else weighted_request)(board,args.model,args.effort,args.max_output_tokens)
    if opponent_limit is not None:
        if single:raise ValueError('Single-node and selected-tree modes are mutually exclusive')
        request=limited_tree_request(board,args.model,args.effort,args.max_output_tokens,opponent_limit)
        save(out/'protocol.json',dict(mode='selected_opponent_tree',opponent_limit=opponent_limit,
             selection='model-estimated plausible replies; opponent policy unspecified, no calibrated coverage claim',
             white_action_coverage='all legal White replies required within every selected branch',api_requests_allowed=1))
    if single:
        if not args.fixed_current_move or not args.condition:raise ValueError('Specify the fixed current and opponent moves')
        request,node=single_node_request(board,args.fixed_current_move,args.condition,args.model,args.effort,args.max_output_tokens)
        save(out/'protocol.json',dict(mode='single_node',initial_fen=board.fen(),fixed_current_move=args.fixed_current_move,
             opponent_move=args.condition,future_fen=node.fen(),state_and_legal_actions='supplied by chess program',
             prior_samples_in_prompt=False,api_requests_allowed=1))
    if getattr(args,'reasoning_summary',None):
        request['reasoning']['summary']=args.reasoning_summary
    save(out/'request.json',request)
    (out/'prompt.txt').write_text(request['input'][0]['content'])
    save(out/'request_started.json',dict(started=time.time(),api_requests_allowed=1,provider='OpenAI',normalization=normalization))
    start=time.time()
    try:
        async with AsyncOpenAI(base_url='https://api.openai.com/v1',api_key=key,max_retries=0,timeout=1500) as client:
            response=await client.responses.create(**request)
    except Exception as exc:
        status=dict(api_requests_attempted=1,error_type=type(exc).__name__,status_code=getattr(exc,'status_code',None),
                    error_code=getattr(exc,'code',None),tree_valid=False,wall_seconds=time.time()-start)
        save(out/'summary.json',status);print(json.dumps(status),flush=True);return
    finally:
        del key
    raw=response.model_dump(mode='json');save(out/'raw_response.json',raw)
    summaries=[s for item in raw.get('output',[]) if item.get('type')=='reasoning' for s in item.get('summary',[])]
    save(out/'reasoning_summary.json',summaries)
    (out/'reasoning_summary.txt').write_text('\n\n'.join(s.get('text','') for s in summaries))
    answer=response.output_text;(out/'answer.txt').write_text(answer)
    status=dict(api_requests=1,provider='OpenAI',model=raw.get('model'),response_status=raw.get('status'),
                incomplete_details=raw.get('incomplete_details'),wall_seconds=time.time()-start,usage=raw.get('usage'),
                tree_valid=False,normalization=normalization,reasoning_summary_items=len(summaries))
    if single:
        status.pop('tree_valid');status['distribution_valid']=False
        try:
            prediction=json.loads(answer);save(out/'prediction.json',prediction)
            validation=validate_node_probabilities(prediction,node);save(out/'validation.json',validation)
            status.update(distribution_valid=validation['valid'] and raw.get('status')=='completed',validation_errors=validation['errors'])
        except (ValueError,KeyError,TypeError) as exc:status['parse_error']=str(exc)
        save(out/'summary.json',status);print(json.dumps(status,indent=2),flush=True);return
    try:
        if direct:
            tree=json.loads(answer);save(out/'raw_probabilities.json',tree)
            audit=[dict(opponent_move=b['move'],raw_probability_sum=sum(e['probability'] for e in b['my_replies']),
                        normalization='none; raw probabilities unchanged') for b in tree['opponent_replies']]
        else:
            weighted=json.loads(answer);save(out/'raw_weights.json',weighted)
            tree,audit=normalize_weighted_tree(weighted)
        save(out/'tree.json',tree);save(out/'normalization.json',audit)
        validation=validate_tree(tree,board,full=True,opponent_limit=opponent_limit);save(out/'validation.json',validation)
        status.update(move_now=tree['move_now'],tree_valid=validation['valid'] and raw.get('status')=='completed',
                      validation_errors=validation['errors'])
        if compared:
            assessment=validate_assessments(tree,board);save(out/'assessment_validation.json',assessment)
            status['assessment_valid']=assessment['valid']
    except (ValueError,KeyError,TypeError) as exc:
        status['parse_or_normalization_error']=str(exc)
    save(out/'summary.json',status);print(json.dumps(status,indent=2),flush=True)


def action_request(board, model, effort, max_output_tokens):
    pieces=', '.join(f'{"White" if p.color else "Black"} {chess.piece_name(p.piece_type)} at {chess.square_name(s)}'
                    for s,p in sorted(board.piece_map().items()))
    prompt=f'''You are the side to move. Choose the legal chess move you would play in this position. Return its UCI notation.
FEN: {board.fen()}
Board (ranks 8 to 1, files a to h):
{board}
Pieces: {pieces}
Legal moves: {", ".join(sorted(m.uci() for m in board.legal_moves))}'''
    return dict(model=model,input=[dict(role='user',content=prompt)],reasoning=dict(effort=effort),
                max_output_tokens=max_output_tokens,store=False)


def select_sampling_branch(forecast, board, condition=None):
    branches=forecast['opponent_replies']
    if condition:
        branches=[b for b in branches if b['move']==condition]
    if len(branches)!=1:raise ValueError('Select one unambiguous opponent condition')
    branch=branches[0]
    selected=dict(move_now=forecast['move_now'],opponent_replies=[branch])
    validation=validate_tree(selected,board,full=True)
    errors=[e for e in validation['errors'] if not (e.startswith('Black conditions: ') and e.endswith(' missing legal moves'))]
    if errors:raise ValueError('Selected branch is not complete and valid: '+str(errors))
    return branch


def qwen_action_request(board, max_output_tokens=32768, seed=None):
    if max_output_tokens>32768:raise ValueError('Existing Qwen server requires an output cap <=32768')
    content=action_request(board,'Qwen/Qwen3-8B','unused',max_output_tokens)['input'][0]['content']
    request=dict(model='Qwen/Qwen3-8B',messages=[dict(role='user',content=content)],temperature=0.6,top_p=0.95,
        max_tokens=max_output_tokens,extra_body=dict(top_k=20,chat_template_kwargs=dict(enable_thinking=True)))
    if seed is not None:request['seed']=seed
    return request


async def sample_action_branch(args, semaphore=None):
    out=Path(args.run_dir);out.mkdir(parents=True,exist_ok=True)
    if (out/'protocol.json').exists():raise RuntimeError('Existing sampling experiment; use a new run directory')
    forecast=json.loads(Path(args.forecast).read_text())
    case=json.loads(Path(args.case_file).read_text()) if args.case_file else CASE
    validation=validate_tree(forecast,root_board(case),full=True,opponent_limit=getattr(args,'opponent_limit',None))
    branch=select_sampling_branch(forecast,root_board(case),args.condition)
    save(out/'full_forecast_validation.json',validation)
    board=root_board(case);board.push_uci(forecast['move_now']);board.push_uci(branch['move'])
    if board.is_game_over():raise ValueError('Cannot sample actions in a terminal state')
    qwen=getattr(args,'provider','openai')=='qwen'
    request=qwen_action_request(board,args.max_output_tokens) if qwen else action_request(board,args.model,args.effort,args.max_output_tokens)
    save(out/'case.json',case)
    save(out/'protocol.json',dict(initial_fen=root_board(case).fen(),sample_fen=board.fen(),
         applied_moves=[forecast['move_now'],branch['move']],samples=args.sample_actions,concurrency=args.concurrency,
         full_forecast_valid=validation['valid'],opponent_limit=getattr(args,'opponent_limit',None),selected_branch_valid=True,
         policy='Fresh action-only calls as specified inside the frozen forecast; no forecast probabilities or prior explanation in input',
         model=request['model'],provider='qwen' if qwen else 'openai',effort=None if qwen else args.effort,
         thinking=qwen,temperature=0.6 if qwen else None,top_p=0.95 if qwen else None,top_k=20 if qwen else None,
         seed_base=getattr(args,'seed',None) if qwen else None,
         max_output_tokens=args.max_output_tokens,retries=0))
    save(out/'frozen_forecast.json',forecast);save(out/'request.json',request)
    if qwen:
        if urlparse(args.base_url).hostname not in ('localhost','127.0.0.1','::1'):raise ValueError('Local server only')
        key='local-not-a-secret';base_url=args.base_url
    else:
        key_path=Path(args.key_file).expanduser()
        if key_path.stat().st_mode & 0o077:raise RuntimeError('Key file must not be group/world accessible')
        key=key_path.read_text().strip();base_url='https://api.openai.com/v1'
        if not key:raise RuntimeError('Empty key file')
    start=time.time();results=[];sem=semaphore if semaphore is not None else asyncio.Semaphore(args.concurrency)
    async with AsyncOpenAI(base_url=base_url,api_key=key,max_retries=0,timeout=1500) as client:
        async def one(i):
            async with sem:
                folder=out/f'sample_{i:02d}';folder.mkdir()
                save(folder/'request_started.json',dict(started=time.time(),api_requests_allowed=1))
                t=time.time();item=dict(index=i,valid=False)
                try:
                    actual_request=dict(request)
                    if qwen:actual_request['seed']=args.seed+getattr(args,'sample_seed_offset',0)+i
                    save(folder/'request.json',actual_request)
                    response=await (client.chat.completions.create(**actual_request) if qwen else client.responses.create(**actual_request))
                    raw=response.model_dump(mode='json');save(folder/'raw_response.json',raw)
                    if qwen:
                        choice=raw['choices'][0];answer=(choice['message'].get('content') or '').strip()
                        status='completed' if choice['finish_reason']=='stop' else 'incomplete'
                        usage=raw.get('usage') or {}
                        normalized_usage=dict(input_tokens=usage.get('prompt_tokens',0),output_tokens=usage.get('completion_tokens',0),total_tokens=usage.get('total_tokens',0))
                        item.update(seed=actual_request['seed'],finish_reason=choice['finish_reason'],provider_usage=usage)
                    else:
                        answer=response.output_text.strip();status=raw.get('status');normalized_usage=raw.get('usage') or {}
                    item.update(answer=answer,model=raw.get('model'),status=status,usage=normalized_usage)
                    legal={m.uci() for m in board.legal_moves}
                    if status=='completed' and answer in legal:
                        item.update(valid=True,move=answer,san=board.san(chess.Move.from_uci(answer)))
                except Exception as exc:
                    item.update(error_type=type(exc).__name__,status_code=getattr(exc,'status_code',None))
                item['wall_seconds']=time.time()-t
                save(folder/'summary.json',item);results.append(item)
                save(out/'progress.json',dict(completed=len(results),planned=args.sample_actions))
                print(json.dumps(item),flush=True)
        await asyncio.gather(*(one(i) for i in range(1,args.sample_actions+1)))
    del key
    results.sort(key=lambda x:x['index'])
    counts=Counter(r['move'] for r in results if r['valid']);n=sum(counts.values())
    predicted={e['move']:e['probability'] for e in branch['my_replies']}
    rows=[dict(move=m,predicted=p,count=counts[m],observed=counts[m]/n if n else None) for m,p in predicted.items()]
    summary=dict(results=results,valid_samples=n,failed_samples=len(results)-n,counts=dict(counts),comparison=rows,
                 total_variation=0.5*sum(abs(r['predicted']-r['observed']) for r in rows) if n else None,
                 usage={k:sum(r.get('usage',{}).get(k,0) for r in results) for k in ['input_tokens','output_tokens','total_tokens']},
                 wall_seconds=time.time()-start)
    save(out/'sampling_summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['results','comparison']},indent=2),flush=True)


async def sample_action_panel(args, semaphore=None):
    out=Path(args.run_dir);out.mkdir(parents=True,exist_ok=True)
    if (out/'panel_protocol.json').exists():raise RuntimeError('Existing sampling panel; do not silently rerun')
    conditions=args.conditions
    if len(set(conditions))!=len(conditions):raise ValueError('Repeated opponent conditions')
    if args.sample_actions<1 or args.concurrency<1:raise ValueError('Positive sampling count and concurrency required')
    forecast=json.loads(Path(args.forecast).read_text())
    case=json.loads(Path(args.case_file).read_text()) if args.case_file else CASE
    for condition in conditions:select_sampling_branch(forecast,root_board(case),condition)
    save(out/'panel_protocol.json',dict(conditions=conditions,samples_per_condition=args.sample_actions,
        total_api_requests=len(conditions)*args.sample_actions,global_concurrency=args.concurrency,
        model=args.model,effort=args.effort,max_output_tokens=args.max_output_tokens,
        forecast_file=args.forecast,retries=0,prior_samples_or_forecast_in_actor_input=False))
    start=time.time();sem=semaphore if semaphore is not None else asyncio.Semaphore(args.concurrency)
    jobs=[]
    for index,condition in enumerate(conditions):
        options=vars(args).copy();options.update(condition=condition,conditions=None,run_dir=str(out/condition),sample_seed_offset=index*args.sample_actions)
        jobs.append(sample_action_branch(argparse.Namespace(**options),semaphore=sem))
    outcomes=await asyncio.gather(*jobs,return_exceptions=True)
    rows=[];errors=[]
    for condition,result in zip(conditions,outcomes):
        if isinstance(result,BaseException):
            errors.append(dict(condition=condition,error_type=type(result).__name__));continue
        summary=json.loads((out/condition/'sampling_summary.json').read_text())
        rows.append(dict(condition=condition,**{k:summary[k] for k in ['counts','valid_samples','failed_samples','total_variation','usage','wall_seconds']}))
    aggregate=dict(branches=rows,errors=errors,wall_seconds=time.time()-start,
        usage={k:sum(r['usage'][k] for r in rows) for k in ['input_tokens','output_tokens','total_tokens']})
    save(out/'panel_summary.json',aggregate);print(json.dumps(aggregate,indent=2),flush=True)


# Compatibility for existing OpenAI experiment runners.
sample_openai_actions=sample_action_branch
sample_openai_panel=sample_action_panel


def qwen_limited_request(board, seed, opponent_limit=5):
    source=limited_tree_request(board,'Qwen/Qwen3-8B','medium',32768,opponent_limit)
    prompt=source['input'][0]['content'].replace(
        'reasoning effort medium, provider-default sampling',
        'thinking enabled, temperature 0.6, top_p 0.95, top_k 20')
    request=make_request(board,seed,full=True)
    request['messages']=[dict(role='user',content=prompt)]
    request['response_format']['json_schema']['schema']=source['text']['format']['schema']
    return request


async def run_qwen_limited(args):
    case=json.loads(Path(args.case_file).read_text()) if args.case_file else CASE
    board=root_board(case);out=Path(args.run_dir);out.mkdir(parents=True,exist_ok=True)
    if (out/'request_started.json').exists():raise RuntimeError('Existing Qwen request; do not silently rerun')
    request=qwen_limited_request(board,args.seed,args.opponent_limit)
    save(out/'case.json',case)
    save(out/'protocol.json',dict(mode='selected_opponent_tree',opponent_limit=args.opponent_limit,
        prompt_source='Same limited_tree_request as OpenAI; only model identity, sampling settings and output cap adapted',
        model=request['model'],max_output_tokens=request['max_tokens'],thinking=True,
        temperature=request['temperature'],top_p=request['top_p'],top_k=request['extra_body']['top_k'],
        api_requests_allowed=1,retries=0,normalization='none; raw probabilities validated unchanged'))
    print(json.dumps(await run_request(args.base_url,out,board,args.seed,full=True,
        request=request,opponent_limit=args.opponent_limit),indent=2),flush=True)


async def main(args):
    if args.provider=='openai':
        if args.sample_actions:
            if not args.forecast:raise ValueError('Action sampling requires a frozen forecast')
            if args.conditions:await sample_openai_panel(args)
            else:await sample_openai_actions(args)
        else:
            if args.forecast:raise ValueError('Set --sample-actions for action sampling')
            await run_openai(args)
    elif not args.base_url:raise ValueError('Qwen local server base URL required')
    elif args.sample_actions:
        if not args.forecast:raise ValueError('Action sampling requires a frozen forecast')
        if args.conditions:await sample_action_panel(args)
        else:await sample_action_branch(args)
    elif args.opponent_limit is not None:
        if args.forecast:raise ValueError('Selected-tree generation does not perform action sampling')
        await run_qwen_limited(args)
    elif args.full_tree:
        if args.forecast:raise ValueError('Full-tree regeneration and action sampling are separate modes')
        await generate_full_trees(args)
    elif args.forecast:await sample_conditions(args)
    else:print(json.dumps(await run_request(args.base_url,args.run_dir,root_board(),args.seed),indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base-url');p.add_argument('--run-dir',required=True)
    p.add_argument('--provider',choices=['qwen','openai'],default='qwen')
    p.add_argument('--model',default='gpt-5.4');p.add_argument('--effort',default='medium')
    p.add_argument('--max-output-tokens',type=int,default=48000)
    p.add_argument('--sample-actions',type=int,default=0)
    p.add_argument('--direct-probabilities',action='store_true')
    p.add_argument('--compare-candidates',action='store_true')
    p.add_argument('--opponent-limit',type=int)
    p.add_argument('--single-node',action='store_true');p.add_argument('--fixed-current-move')
    p.add_argument('--reasoning-summary',choices=['auto','concise','detailed'])
    p.add_argument('--case-file');p.add_argument('--condition')
    p.add_argument('--key-file',default='~/.config/self-prediction-game/openai_api_key')
    p.add_argument('--seed',type=int,default=20261201);p.add_argument('--forecast')
    p.add_argument('--full-tree',action='store_true')
    p.add_argument('--conditions',nargs='+');p.add_argument('--repeats',type=int,default=20);p.add_argument('--concurrency',type=int,default=4)
    asyncio.run(main(p.parse_args()))
