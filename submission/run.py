"""Run the FALCON evaluator with a prepared TCN bundle."""
import argparse
import json
from pathlib import Path
from falcon_challenge.config import FalconConfig, FalconTask
from falcon_challenge.evaluator import FalconEvaluator
from .decoder import TCNDecoder

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', choices=['m1','m2','h1'], required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--evaluation', choices=['local','remote'], default='local')
    p.add_argument('--phase', choices=['minival','test'], default='minival')
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--results', type=Path, help='Save local evaluator output as JSON')
    a = p.parse_args()
    decoder = TCNDecoder(FalconConfig(task=FalconTask[a.task]), a.model, a.batch_size)
    result = FalconEvaluator(eval_remote=a.evaluation == 'remote', split=a.task, dataloader_workers=0).evaluate(decoder, phase=a.phase)
    if result is not None:
        print(json.dumps(result, indent=2, default=str), flush=True)
        if a.results:
            a.results.parent.mkdir(parents=True, exist_ok=True)
            a.results.write_text(json.dumps(result, indent=2, default=str) + '\n')

if __name__ == '__main__':
    main()
