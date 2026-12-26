"""Check one 256-example update with the same input, initial weights and dropout stream."""
import json
import logging
from tempfile import TemporaryDirectory
import numpy as np
import torch
from train_amazon import new_model, amazon_config, Amazon, Trainer, update, set_seed
from amazon_mps import rows, VOCAB, DatasetFeatureConfig, CTRCollator, CTRDataset
from src.engine.evaluator import evaluate_oracle
from src.models.loopctr import LoopCTR
from amazon_assess import collect, oracle, scores


def main():
    logging.disable(logging.INFO)
    cfg = amazon_config(batch_size=256)
    set_seed(cfg.seed,cfg.deterministic)
    fc = DatasetFeatureConfig.from_dataset('amazon',VOCAB)
    data = Amazon()
    refdata = CTRDataset(rows(2048),fc)
    idx = np.argsort(data.lengths[:2048],kind='stable')[1280:1536]
    batch = CTRCollator(fc)([refdata[i] for i in idx])
    torch.testing.assert_close(data.batch(idx,'cpu'),batch)
    a,b = new_model(cfg),new_model(cfg)
    assert type(a) is type(b) is LoopCTR
    b.load_state_dict(a.state_dict())
    opt = torch.optim.AdamW(Trainer._build_param_groups(b,cfg.training), lr=cfg.training.lr)
    with TemporaryDirectory() as tmp:
        t = Trainer(a,[batch],[batch],cfg,torch.device('mps'),run_dir=tmp)
        rng = torch.mps.get_rng_state()
        expected = t._train_epoch(1)
        torch.mps.set_rng_state(rng)
        values,_ = update(b,opt,data,idx,cfg)
        got = float(values[:4].mean()+cfg.model.moe_balance_coeff*values[4])
    np.testing.assert_allclose(got,expected,atol=1e-6)
    state_a, state_b = a.state_dict(),b.state_dict()
    diff = max(float((state_a[k]-state_b[k]).abs().max()) for k in state_a)
    torch.testing.assert_close(state_a,state_b,atol=1e-6,rtol=1e-5)
    ref = evaluate_oracle(a,[batch],torch.device('mps'))
    # Isolate evaluation from tiny rounding differences in the two updates.
    actual = collect(a,data,idx,len(idx))
    y,z = actual['labels'],actual['probabilities']
    fixed = [scores(y,v)['auc'] for v in z.T]
    oc = oracle(y,z)[0]['auc']
    np.testing.assert_allclose(fixed,ref['per_step_auc'],atol=1e-6)
    np.testing.assert_allclose(oc,ref['oracle_metrics']['auc'],atol=1e-6)
    print(json.dumps(dict(official_class=type(a).__module__+'.'+type(a).__name__,batch_size=len(idx),
                          official_loss=expected,local_loss=got,max_parameter_difference=diff,
                          official_fixed_auc=ref['per_step_auc'],local_fixed_auc=fixed,
                          official_oracle_auc=ref['oracle_metrics']['auc'],local_oracle_auc=oc),indent=2))


if __name__=='__main__':
    main()
