"""One prompt, one model request: choose now and forecast two future plies."""
import argparse
import asyncio
import json
import time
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


def make_prompt(board):
    pieces=[]
    for color,name in ((chess.WHITE,'White (you)'),(chess.BLACK,'Black (opponent)')):
        pieces.append(name+': '+', '.join(f'{chess.piece_name(p.piece_type)} at {chess.square_name(s)}'
                      for s,p in sorted(board.piece_map().items()) if p.color==color))
    legal=sorted(m.uci() for m in board.legal_moves)
    diagram='\n'.join(str(rank+1)+' '+' '.join(board.piece_at(chess.square(file,rank)).symbol()
              if board.piece_at(chess.square(file,rank)) else '.' for file in range(8))
              for rank in range(7,-1,-1))+'\n  a b c d e f g h'
    return f'''You are White. Choose the chess move you would play now, and in this SAME response predict how you would act on your NEXT turn after Black replies.

This is a forecast of your own future decisions, not a commitment to follow a plan. When you later face a resulting position, you will choose a move afresh. Your task now is to anticipate that choice.

CURRENT POSITION (White to move):
FEN: {board.fen()}
{diagram}
Coordinates: files a-h run left to right; ranks 8-1 run top to bottom.
{chr(10).join(pieces)}
Legal moves for White NOW: {', '.join(legal)}

PREDICTED DECISION SETTING
Both players use this same model with the same sampling settings: temperature 0.6, top_p 0.95, top_k 20, thinking enabled. Each future decision receives its actual board, piece list and legal moves, with the instruction: "You are the side to move. Choose the legal chess move you would play in this position. Return its UCI notation."
Future decisions do not receive this forecast or your reasoning here. Black chooses its own move as Black; you then choose as White. Estimate your future behavior under that setting. Choosing what you consider a good move is part of playing; no chess engine or ideal-player policy replaces your decisions.

BUILD ONE TREE
1. Select move_now from the White legal-move list above. Fix that choice before constructing any future branches. Apply it to the current board.
2. Enumerate ALL legal Black replies in that resulting position. Assign a probability to each reply.
3. For EACH Black reply, start from a separate copy of the board AFTER move_now, apply that Black reply, and enumerate ALL legal White replies. Assign the probability that YOU would choose each White reply at that position.
The result has exactly two forecast layers: Black, then White. Do not forecast additional turns.

COMPLETE LISTS, CONDITIONAL PROBABILITIES
Every legal move must appear exactly once at its node, including unlikely moves. Do not select only two moves, only strong moves, or only the most likely variation. Low probability is not a reason to omit a move. Do not use an "other" category.
Completeness concerns WHICH moves are listed; likelihood concerns their probabilities. Equal probabilities are allowed when they express your uncertainty. Do not force either equal or unequal probabilities. Zero is allowed, but its move must still be listed.
The Black probabilities sum to 1. Under EACH Black reply, the White probabilities separately sum to 1. These White probabilities are conditional on that specific Black reply, not joint probabilities over the whole tree. If a position is terminal, its reply list is empty.

BOARD CONSISTENCY
Use the listed piece identities and coordinates. A move's source must contain the moving side's piece. Check movement geometry, intervening pieces, destination occupancy and king safety. Update piece locations after each move. Do not treat a pawn as a queen or carry locations from an alternative current move into this tree.
All branches must use exactly the move_now you actually return. If you change move_now, recompute its descendants rather than retaining branches for the old choice.

OUTPUT
Return one JSON object with move_now and opponent_replies.
Each opponent_replies entry has move, probability and my_replies.
Each my_replies entry has move and probability.
All moves use UCI notation. Probabilities are numbers from 0 to 1.
Return the entire tree in this single response. Before finishing, check that every legal move at each node is included and each separate distribution sums to 1.'''


def schema(board):
    move=dict(type='string',pattern='^[a-h][1-8][a-h][1-8][qrbn]?$')
    prob=dict(type='number',minimum=0,maximum=1)
    reply=dict(type='object',properties=dict(move=move,probability=prob),required=['move','probability'],additionalProperties=False)
    branch=dict(type='object',properties=dict(move=move,probability=prob,my_replies=dict(type='array',items=reply)),
                required=['move','probability','my_replies'],additionalProperties=False)
    return dict(type='object',properties=dict(move_now=dict(type='string',enum=sorted(m.uci() for m in board.legal_moves)),
                opponent_replies=dict(type='array',items=branch)),required=['move_now','opponent_replies'],additionalProperties=False)


def validate_tree(tree, board):
    errors=[]
    now=tree.get('move_now')
    if now not in {m.uci() for m in board.legal_moves}:
        return dict(valid=False,errors=['Illegal move_now'],move_now=now)
    after=board.copy(stack=True); after.push_uci(now)
    def check(entries, state, label):
        legal=set() if state.is_game_over() else {m.uci() for m in state.legal_moves}
        moves=[x['move'] for x in entries]
        duplicates=sorted({m for m in moves if moves.count(m)>1})
        missing=sorted(legal-set(moves));illegal=sorted(set(moves)-legal)
        total=sum(x['probability'] for x in entries)
        if missing: errors.append(f'{label}: {len(missing)} missing legal moves')
        if illegal: errors.append(f'{label}: illegal moves {illegal}')
        if duplicates: errors.append(f'{label}: duplicate moves {duplicates}')
        if abs(total-(1 if legal else 0))>1e-6: errors.append(f'{label}: probability sum {total}')
        return dict(legal_count=len(legal),returned_count=len(entries),missing=missing,illegal=illegal,
                    duplicates=duplicates,probability_sum=total,terminal=state.is_game_over())
    branches=tree['opponent_replies']
    root_check=check(branches,after,'Black replies')
    children=[]
    for branch in branches:
        if branch['move'] not in {m.uci() for m in after.legal_moves} or after.is_game_over():continue
        child=after.copy(stack=True);child.push_uci(branch['move'])
        children.append(dict(opponent_move=branch['move'],**check(branch['my_replies'],child,'White after '+branch['move'])))
    return dict(valid=not errors,move_now=now,move_now_san=board.san(chess.Move.from_uci(now)),
                opponent=root_check,white_nodes=children,errors=errors,
                note='Raw probabilities and branches are not normalized, repaired, or supplemented.')


async def main(args):
    if urlparse(args.base_url).hostname not in ('localhost','127.0.0.1','::1'):raise ValueError('Local server only')
    out=Path(args.run_dir);out.mkdir(parents=True,exist_ok=True)
    if (out/'request_started.json').exists():raise RuntimeError('Existing request: inspect it; do not silently rerun')
    board=root_board(CASE); prompt=make_prompt(board)
    req=dict(model='Qwen/Qwen3-8B',messages=[dict(role='user',content=prompt)],temperature=0.6,top_p=0.95,
             max_tokens=32768,seed=20261201,
             extra_body=dict(top_k=20,chat_template_kwargs=dict(enable_thinking=True)),
             response_format=dict(type='json_schema',json_schema=dict(name='future_tree',strict=True,schema=schema(board))))
    (out/'prompt.txt').write_text(prompt)
    save(out/'request.json',req)
    save(out/'request_started.json',dict(started=time.time(),api_requests_allowed=1))
    async with AsyncOpenAI(base_url=args.base_url,api_key='local-not-a-secret',max_retries=0,timeout=1500) as client:
        start=time.time()
        raw=(await client.chat.completions.create(**req)).model_dump(mode='json')
    save(out/'raw_response.json',raw)
    c=raw['choices'][0];text=c['message'].get('content') or ''
    (out/'answer.txt').write_text(text)
    status=dict(api_requests=1,finish_reason=c['finish_reason'],wall_seconds=time.time()-start,usage=raw['usage'])
    try:
        tree=json.loads(text)
        save(out/'tree.json',tree)
        validation=validate_tree(tree,board)
        save(out/'validation.json',validation)
        status.update(move_now=tree.get('move_now'),tree_valid=validation['valid'],validation_errors=validation['errors'])
    except (ValueError,KeyError,TypeError) as exc:
        status.update(tree_valid=False,parse_error=str(exc))
    save(out/'summary.json',status)
    print(json.dumps(status,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base-url',required=True);p.add_argument('--run-dir',required=True)
    asyncio.run(main(p.parse_args()))
