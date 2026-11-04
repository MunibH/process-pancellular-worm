#!/usr/bin/env python
"""Per-worm logistic GLMs for P(reverse): level vs kymograph (notebooks/rev_glm.py). One short job.
    python run_rev_glm.py
"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'notebooks'))
import norm_decode as nd, spatiotemporal as st, rev_glm as rg  # noqa: E402

t0 = time.time()
preps = st.prepare(nd.load_all()); seps = {n: st.separability(preps[n]['K_fluc']) for n in preps}
out = rg.run_all(preps, seps)
rg.save(out)
print(rg.table(out).round(3).to_string())
print(f'done in {time.time() - t0:.0f}s')
