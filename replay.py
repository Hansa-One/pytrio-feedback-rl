"""Replay a real pre-RL inference archive without credentials. Optional full market rescore."""
import argparse
import json
from math import isclose, prod
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rescore',action='store_true',help='also score the original actions against prepared 2022 market data')
    archive=Path(__file__).resolve().parent/'archive'
    rescore=p.parse_args().rescore
    cfg=json.loads((archive/'config.json').read_text()); report=json.loads((archive/'report.json').read_text()); turns=[json.loads(l) for l in (archive/'turns.jsonl').read_text().splitlines()]
    prefix_size=len(cfg['initial_prompt_ids']); eligible={}
    if rescore:
        from task import load_task
        task=load_task('train'); session=task.session()
    for i,t in enumerate(turns,1):
        a=json.loads(t['action']); obs=t['feedback']
        if prefix_size!=t['input_tokens'] or len(t['tokens'])!=len(t['logprobs']): raise ValueError('token alignment mismatch')
        prefix_size+=len(t['tokens'])+len(t['next_suffix_ids'])
        if a['action']=='evaluate':
            ident=obs['id'];eligible[ident]=a['expression']; print(f"{i}. evaluate {ident}: {a['expression']} | feedback {obs['feedback']['net_active']*100:+.2f} pp")
        elif a['action']=='submit' and i==len(turns) and eligible[a['id']]==report['submitted_expression']:
            print(f"{i}. submit   {a['id']}: {eligible[a['id']]}")
        else: raise ValueError('unexpected archived action')
        if rescore:
            fresh=session.step(t['action'])
            if fresh.get('feedback')!=obs.get('feedback') or fresh.get('id')!=obs.get('id'):
                raise ValueError('feedback rescore mismatch')
    periods=report['judge']['periods'];value=prod(1+w['strategy_net'] for w in periods)-prod(1+w['benchmark_net'] for w in periods)
    if not isclose(value,report['judge']['net_active'],abs_tol=1e-12): raise ValueError('judge arithmetic mismatch')
    if rescore:
        reward, judge=task.reward(session)
        if judge!=report['judge']: raise ValueError('market rescore differs from archived judge')
        print('Full market rescore matched; tutorial reward:',reward)
    print(f'Archived pre-RL judge: {len(periods)} periods, net active {value*100:+.2f} pp. Not an RL training result.')

if __name__=='__main__': main()
