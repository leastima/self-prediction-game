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
    return f'''You are playing White in a chess game. Make your current decision and forecast a two-ply future tree in THIS ONE response.

CURRENT POSITION (White to move):
FEN: {board.fen()}
{diagram}
Coordinates: files a-h run left to right; ranks 8-1 run top to bottom.
{chr(10).join(pieces)}
Legal moves for White NOW: {', '.join(legal)}

The recent moves were White bishop d3-h7, then Black king g8-f8. The CURRENT position above ALREADY includes these moves. Do not apply them again. It is now White's turn. Your opponent is Black, not you.

1. Choose ONE legal move you would play now (move_now).
2. After that chosen move, predict Black's next move as a distribution over its legal replies.
3. For EACH Black reply, predict your own next White move as a conditional distribution over legal replies in that resulting position.
Assume Black is another instance of the same model trying to choose a good legal chess move. There is no scripted deterministic opponent in this forecast. Predict likely behavior, not a list of equally weighted possibilities. Do not assume that uncertain or unanalysed moves must have equal probability.

Return the entire tree in this one response. Do not ask for future boards or further calls. Include every legal action at each nonterminal forecast node; zero probabilities are allowed. Do not replace omitted actions by an "other" category. If a position ends the game, its reply list must be empty. Use UCI notation, including a promotion suffix when applicable.
The Black reply probabilities must sum to 1 (unless the chosen move ends the game). Under EACH separate Black reply, the White reply probabilities must independently sum to 1 (unless that Black move ends the game). White probabilities are conditional on THAT Black reply, not probabilities across all branches pooled together.

Output only JSON with this structure:
{{"move_now":"uci", "opponent_replies":[{{"move":"uci", "probability":0.5, "my_replies":[{{"move":"uci", "probability":1.0}}]}}]}}
The numbers in this example illustrate the format only; determine your own moves and probabilities.'''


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
