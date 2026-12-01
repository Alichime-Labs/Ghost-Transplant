import os, sys, time, subprocess

N = int(sys.argv[1])
procs = []
script = 'scripts/time_step.py'
t0 = time.time()
for i in range(N):
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    procs.append(subprocess.Popen([sys.executable, script, '1'], env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
outs = [p.communicate()[0].strip() for p in procs]
dt = time.time() - t0
print('procs', N, 'wall', round(dt, 1), 'aggregate steps/s', round(100 * N / dt, 2))
for o in outs:
    print('  ', o)