import time, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ghost import tasks, train as T
from ghost.model import build_model
T.set_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
m = build_model({}); s = tasks.BatchStream('add3', 1, 'train', 64, 1)
o = T.make_optimizer(m, 1e-3)
t0 = time.time()
T.train_phase(m, s, o, 100, 1e-3, 0.01)
print('100 steps', round(time.time() - t0, 2), 'threads', T.torch.get_num_threads())