"""Freeze validation-chosen models and policy variants, without loading the test file."""
from loop_policy import *
import hashlib

params=config_fit(np.ones(len(data('validation')['users']),bool))
export={}
for name,(w,b) in params.items():
    export[name+'_w']=w
    export[name+'_b']=b
np.savez(OUT/'projections.npz',**export)
manifest=dict(
    controls=['shrink','sampling','meta','linear','rich','pair','shuffled'],
    fixed=[0,1,2,3], modes=['strict','backtrack','one_three','one_three_back','fullscan'],
    gate=['linear','rich','pair'],random_permutations=10,
    focal=['shrink_strict','sampling_strict','linear_backtrack','rich_strict',
           'rich_backtrack','rich_gate_backtrack','pair_strict','pair_backtrack',
           'pair_gate_backtrack','shuffled_backtrack'],
    reference_depth=2, comment='Depth 2 maximized validation AUC and was the best published internal test baseline in the preceding study. Primary single-item learned rule uses a validation-calibrated zero-depth reference; same-user pairs are a separate diagnostic.',
    projections=hashlib.sha256((OUT/'projections.npz').read_bytes()).hexdigest(),
    checkpoint=hashlib.sha256((RUN/'best.pt').read_bytes()).hexdigest(),
    source=hashlib.sha256((ROOT/'loop_policy.py').read_bytes()).hexdigest())
(OUT/'frozen.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(manifest)
