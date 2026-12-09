"""Inference-only extension of the one-step comparison to three archived market tasks."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from rollout import run_episode, compact_observation
from task import Task
from core.data import load_market
from train import experiment_config, sha, json_file, append

SEEDS = [101, 102, 103, 104]
YEARS = (2022, 2023, 2024)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, required=True, help='parent tutorial containing archived feedback30-repeat tasks and work/ markets')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execute', action='store_true', help='sample once; otherwise only replay archived outputs')
    a = p.parse_args(); out = a.output
    ref = Path(__file__).resolve().parent / 'results'; cp = json.loads((ref/'train/checkpoint.json').read_text()); baseline=json.loads((ref/'eval/config.json').read_text())
    arms = {'initial':cp['initial_sampler'], 'trained':cp['final_sampler']}
    assert cp['config_sha256']==baseline['training_config_sha256'] and cp['confirmed_optimizer_updates']==1 and cp['status']=='completed' and arms['initial']!=arms['trained']
    tasks={}; markets={}
    for year in YEARS:
        cfg=json.loads((a.project/f'examples/feedback30-repeat/{year}/config.json').read_text()); market=a.project/f'work/feedback30-repeat-{year}'
        assert sha(market/'manifest.json')==cfg['manifest_sha256']; markets[year]=market
        tasks[str(year)]={k:cfg[k] for k in ('feedback','judge','manifest_sha256')}
    plan=dict(tasks=tasks,arms=arms,seeds=SEEDS,model=baseline['model'],sampling=baseline['sampling'],training_steps=0,protocol='same 3 evaluations + submit as one-step paired evaluation; no resampling')
    if a.execute:
        import pytrio as trio
        from transformers import AutoTokenizer
        tokpath=Path('work/qwen38-27b-tokenizer');current=experiment_config(tokpath)
        assert all(current[k]==baseline[k] for k in ('sampling','tokenizer','prompt_sha256','seed_derivation'))
        out.mkdir(parents=True,exist_ok=False); json_file(out/'plan.json',plan)
        tok=AutoTokenizer.from_pretrained(tokpath,local_files_only=True); service=trio.ServiceClient(api_key=os.environ['PYTRIO_API_KEY']);clients={k:service.create_sampling_client(base_model=plan['model'],model_path=v) for k,v in arms.items()}
    else:
        assert json.loads((out/'plan.json').read_text())==plan
    result={}
    for year,market in markets.items():
        task=Task(SimpleNamespace(**tasks[str(year)]),load_market(market/'market.parquet')); file=out/f'{year}.jsonl'; totals={}
        if a.execute:
            for arm,client in clients.items():
                for seed in SEEDS:
                    ep=run_episode(client,tok,task,seed);ep['arm']=arm;append(file,ep)
        rows=[json.loads(line) for line in file.read_text().splitlines()];assert [(r['arm'],r['seed']) for r in rows]==[(arm,s) for arm in arms for s in SEEDS]
        for arm in arms:
            sub=[r for r in rows if r['arm']==arm]; values=[]; rewards=[]; formulas=[]
            for r in sub:
                sess=task.session()
                for t in r['turns']:assert compact_observation(sess.step(t['action']))==t['observation']
                reward,j=task.reward(sess);assert reward==r['reward'] and j==r['judge'];values.append(j['net_active'] if j else None); rewards.append(reward); formulas.append(sess.outcome(j)['submitted_expression'])
            valid=[x for x in values if x is not None]; totals[arm]=dict(values=values,mean_active=mean(valid) if valid else None,rewards=rewards,mean_reward=mean(rewards),valid=len(valid),formulas=formulas)
        delta=[b-a for a,b in zip(totals['initial']['values'],totals['trained']['values']) if a is not None and b is not None];totals['paired_active_delta']=mean(delta) if delta else None;totals['paired_valid']=len(delta);result[str(year)]=totals;print(year,totals['initial']['mean_active'],totals['trained']['mean_active'],totals['paired_active_delta'],len(delta),flush=True)
    json_file(out/'report.json',result)

if __name__=='__main__':main()
