"""Diagnostics on the held-out validation set only, without changing the training process."""
from amazon_assess import collect, analyze, fit_rules, RUN, new_model, amazon_config, CACHE, Amazon
import torch
import numpy as np
import json

if __name__ == '__main__':
    checkpoint = torch.load(RUN/'latest.pt',map_location='cpu',weights_only=True)
    cfg = amazon_config()
    assert cfg.to_dict()==checkpoint['config']
    model = new_model(cfg)
    model.load_state_dict(checkpoint['model'])
    idx = np.load(CACHE/'valid_idx.npy')
    rows = collect(model,Amazon(),idx,cfg.training.test_batch_size)
    epoch, step = checkpoint['epoch'], checkpoint['step']
    output = RUN/f'preview_valid_e{epoch}_s{step}'
    np.savez(output.with_suffix('.npz'),**rows)
    results = dict(epoch=epoch,step=step,split='validation',metrics=analyze(rows,fit_rules(rows)))
    output.with_suffix('.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    print(output,results['metrics']['fixed'],results['metrics']['oracle'])
