import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from ghost import train as T
from ghost.model import build_model


def test_execute_w0_is_the_seeded_model():
    with tempfile.TemporaryDirectory() as root:
        spec = {'run_id': 's0_W0', 'kind': 'w0', 'seed': 7, 'model': {}, 'exp_seed': 0}
        T.execute(spec, root)
        sd = torch.load(os.path.join(root, 's0_W0', 'weights.pt'), map_location='cpu',
                        weights_only=False)
        torch.manual_seed(7)
        ref = build_model({}).state_dict()
        for k, v in ref.items():
            assert torch.equal(v, sd[k]), k


def test_train_branches_from_w0():
    with tempfile.TemporaryDirectory() as root:
        T.execute({'run_id': 's0_W0', 'kind': 'w0', 'seed': 3, 'model': {}, 'exp_seed': 0}, root)
        w0 = torch.load(os.path.join(root, 's0_W0', 'weights.pt'), map_location='cpu',
                        weights_only=False)
        spec = {'run_id': 's0_H', 'kind': 'train', 'seed': 999, 'init_from': 's0_W0',
                'model': {}, 'batch': 8, 'lr': 0.0, 'wd': 0.0, 'warmup': 1,
                'phases': [{'op': 'sort', 'data_seed': 11, 'batch_seed': 12, 'steps': 3}],
                'eval_after_all': []}
        T.execute(spec, root)
        out = torch.load(os.path.join(root, 's0_H', 'weights.pt'), map_location='cpu',
                         weights_only=False)
        # lr=0 and wd=0: the branch must stay bit-identical to W0
        for k, v in w0.items():
            assert torch.equal(v, out[k]), k


def test_manifest_puts_every_model_on_w0():
    import subprocess
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, 'm.jsonl')
        subprocess.run([sys.executable, 'scripts/build_manifest.py', '--config', 'configs/v2.json',
                        '--mode', 'poscontrol', '--seeds', '201', '--out', out],
                       check=True, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        specs = [json.loads(l) for l in open(out)]
        w0s = [s['run_id'] for s in specs if s['kind'] == 'w0']
        trains = [s for s in specs if s['kind'] == 'train']
        assert w0s == ['v2_s201_p0_W0']
        assert trains and all(s.get('init_from') == 'v2_s201_p0_W0' for s in trains)
        assert not [s for s in specs if s['run_id'].endswith(('_H', '_N', '_P', '_Q', '_R'))]
