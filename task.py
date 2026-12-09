"""One fixed feedback window and one disjoint judge window per tutorial task."""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

from core.data import load_market
from core.environment import Session
from core.scoring import Scorer


@dataclass(frozen=True)
class Spec:
    year: int
    market_sha256: str
    manifest_sha256: str

    @property
    def feedback(self):
        return (f'{self.year}-09-01', f'{self.year}-09-30')

    @property
    def judge(self):
        return (f'{self.year}-10-01', f'{self.year}-11-30')


SPECS = {
    'train': Spec(2022, '94312071daf937e2d5639186dd88417faf4207d9795a848cf8f4e09ec9127e51',
                  'ce111e56d5afb86855409769dc789a046a036b1ecd6392c3506ff54e639dbd63'),
    'eval': Spec(2023, 'b786c66efb4b1a9abe00a0721db7d3e4b0f65a8228e45ebd61388b2830fbecc2',
                 '2401fda8be5ca198bd89284d83953ea87b7031dc054fc778e2a518825d34550f'),
}


class Task:
    def __init__(self, spec, market):
        self.spec = spec
        def scorer(window):
            start, end = window
            return Scorer({k:v.loc[:end] for k,v in market.items()}, start, end,
                          pool_size=30, top_k=5, cost_bps=10)
        self._feedback = scorer(spec.feedback)
        self._judge = scorer(spec.judge)

    def session(self):
        session = Session(self._feedback.score, alpha=True)
        session.budget = 3
        return session

    def reward(self, session):
        if not session.done:
            raise ValueError('judge is only available after termination')
        if session.submission is None:
            return -1.0, None
        judge = self._judge.score(session.submission)
        value = judge['net_active']
        if value is None or not math.isfinite(value):
            raise ValueError(f'unscorable judge: {judge["errors"]}; no update')
        return max(-0.5, min(0.5, value)), judge


def load_task(split):
    spec = SPECS[split]
    directory = Path('work')/split
    data = (directory/'manifest.json').read_bytes()
    if sha256(data).hexdigest()!=spec.manifest_sha256 or json.loads(data)['generated']['sha256']!=spec.market_sha256:
        raise ValueError(f'{split}: expected the fixed example data. Check the dependency versions and revision.')
    return Task(spec, load_market(directory/'market.parquet'))
