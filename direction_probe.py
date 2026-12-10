"""Paired, inference-only direction probe. Run from the Part 2 bundle root."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path

from core.factors import compile_factor
from rollout import MODEL, SAMPLING, CHAT_TEMPLATE_KWARGS, compact_observation, continuation_suffix
from task import load_task

ANCHOR = 'rank(delay(close,1)/close-1)'
SEED = 101
SYSTEM = ('You are an A-share factor researcher. You inherit E1, its expression and actual visible-window '
          'feedback. Make exactly one new proposal, then use the feedback to submit either E1 or the new '
          'eligible ID. Return only the requested JSON object, no prose, markdown or invented feedback. '
          'Proposal keys: action=evaluate and expression. Submission keys: action=submit and id. '
          'Allowed fields: open,close,volume,amount. Functions: delay(x,n),ts_mean(x,n),ts_std_dev(x,n),rank(x). '
          'Rank is a same-day percentile. Windows are positive integer literals. + - * / allowed. '
          'Portfolio: highest 5 of 30 liquid stocks; feedback is net return minus equal-weight pool benchmark.')
CONDITIONS = {
    'free': 'Use the feedback to decide whether to refine the current hypothesis or test a different one. Choose for yourself.',
    'switch_requested': 'Test a different economic hypothesis; do not just change a window or coefficient. You choose the new hypothesis.',
}


def read(path): return json.loads(path.read_text())
def write(path, value): path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def describe(expr):
    tree = ast.parse(expr, mode='eval')
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant): node.value = 1
    return names, ast.dump(tree)


def top5(scorer, expr):
    factor = compile_factor(expr, alpha=True)
    path = []
    for signal, _, _ in scorer._periods:
        pool = scorer._pool(signal)
        history = {k: scorer.market[k].iloc[:signal+1].loc[:,pool] for k in ('open','close','volume','amount')}
        scores = factor.evaluate(history).iloc[-1].dropna().sort_index().sort_values(ascending=False,kind='stable')
        if len(scores)<5: raise ValueError('unscorable candidate')
        path.append(set(scores.index[:5]))
    return path


def main():
    import pytrio as trio
    from transformers import AutoTokenizer
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execute', action='store_true', help='paid inference only, 8 single completions max')
    p.add_argument('--checkpoint', type=Path, default=Path('results/train/checkpoint.json'));args=p.parse_args();out=args.output
    task=load_task('eval'); scorer=task._feedback; anchor_path=top5(scorer,ANCHOR);names,key=describe(ANCHOR)
    tok=AutoTokenizer.from_pretrained('work/qwen38-27b-tokenizer', local_files_only=True)
    plan=dict(task='2023 autumn public development',anchor=ANCHOR,model=MODEL,seed=SEED,conditions=CONDITIONS,
              system=SYSTEM,sampling=SAMPLING,threshold='changed AST ignoring numeric literals AND mean visible Top5 replacement >= 0.4; interpret economic mechanism separately',
              resampling=False, training_steps=0)
    if args.execute:
        cp=read(args.checkpoint);assert cp['status']=='completed' and cp['confirmed_optimizer_updates']==1
        paths={'initial':cp['initial_sampler'],'trained':cp['final_sampler']};assert all(paths.values()) and paths['initial']!=paths['trained']
        plan['sampler_fingerprints']={k:hashlib.sha256(v.encode()).hexdigest() for k,v in paths.items()};out.mkdir(parents=True,exist_ok=False);write(out/'plan.json',plan)
        service=trio.ServiceClient(api_key=os.environ['PYTRIO_API_KEY']);samplers={k:service.create_sampling_client(base_model=MODEL,model_path=v) for k,v in paths.items()}
    else:
        saved=read(out/'plan.json');assert all(saved[k]==v for k,v in plan.items())
    results={}; pending=[]
    for condition,instruction in CONDITIONS.items():
        for arm in ('initial','trained'):
            session=task.session(); seed_obs=session.step(json.dumps(dict(action='evaluate',expression=ANCHOR)));assert seed_obs['id']=='E1'
            start=json.dumps({'inherited_expression':ANCHOR,'observation':compact_observation(seed_obs),'task':instruction},separators=(',',':'))
            text=tok.apply_chat_template([dict(role='system',content=SYSTEM),dict(role='user',content=start)],**CHAT_TEMPLATE_KWARGS)
            ids=tok.encode(text,add_special_tokens=False); path=out/f'{condition}-{arm}.jsonl'; trace=[] if args.execute else [json.loads(l) for l in path.read_text().splitlines()]; row=dict(anchor_visible=seed_obs['feedback']['net_active'],candidate=None)
            for turn in range(2):
                prefhash=hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                if args.execute:
                    resp=samplers[arm].sample(trio.ModelInput.from_ints(ids),num_samples=1,sampling_params=trio.SamplingParams(**SAMPLING,seed=SEED+turn,stop=[tok.eos_token_id])).result();seq=resp.sequences[0];tokens=list(seq.tokens);lp=list(seq.logprobs);assert resp.input_tokens==len(ids) and resp.output_tokens==len(tokens)==len(lp)
                else:
                    tokens=trace[turn]['tokens'];lp=trace[turn]['logprobs'];assert trace[turn]['prefix_sha256']==prefhash
                end=tokens[-1:]==[tok.eos_token_id];raw=tok.decode(tokens[:-1] if end else tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                try: action=json.loads(raw)
                except ValueError: action=None
                phase=('evaluate','submit')[turn]; allowed=isinstance(action,dict) and action.get('action')==phase
                obs=session.step(raw if allowed else 'null');view=compact_observation(obs)
                if turn==0 and 'id' in obs:
                    expr=action['expression'];fields,structure=describe(expr);new_path=top5(scorer,expr);replaced=[len(a-b) for a,b in zip(anchor_path,new_path,strict=True)];rate=sum(replaced)/(5*len(replaced));row.update(candidate=expr,visible=obs['feedback']['net_active'],added_identifiers=sorted(fields-names),structure_changed=structure!=key,replaced_counts=replaced,replacement_rate=rate,material_revision=structure!=key and rate>=.4)
                if turn==0:view.update(phase='submit_only',instruction='Now submit one issued ID only.',eligible_ids=['E1']+(['E2'] if 'id' in obs else []))
                ext=continuation_suffix(tok,view,end) if turn==0 else []; entry=dict(turn=turn+1,raw=raw,observation=view,tokens=tokens,logprobs=lp,prefix_sha256=prefhash,next_suffix_ids=ext)
                if args.execute:
                    with path.open('a') as f:f.write(json.dumps(entry,ensure_ascii=False,allow_nan=False)+'\n')
                else: assert entry==trace[turn]
                ids.extend(tokens);ids.extend(ext)
            row['submitted_id']=session.submitted_id;results[f'{condition}/{arm}']=row;pending.append((session,row))
    for session,row in pending:
        row['heldout_net_active']=task.reward(session)[1]['net_active'] if session.submission else None
    if args.execute:write(out/'report.json',results)
    else: assert results==read(out/'report.json')
    print(json.dumps(results,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
