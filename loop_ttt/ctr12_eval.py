"""Counterfactual role stops on both independent and shared Amazon blocks."""
import numpy as np
import torch

from loop_ttt.role_metrics import Panel, contrast

ROLES = ('user', 'item', 'category', 'sequence')
EXITS = tuple(f'exit{i}' for i in range(4))
STOPS = tuple(f'{role}@{d}' for role in ROLES for d in (1, 2))
COLUMNS = EXITS + STOPS


@torch.inference_mode()
def variants(model, batch):
    """Simultaneous updates. An exited role stays visible as context at every later step."""
    if model.training or model.loop_count != 3 or 'labels' in batch:
        raise ValueError('Require eval mode with three blocks and no labels')
    names = [f.name for f in model.embedding.fc.sparse_features]
    if names != ['user_id', 'target_item_id', 'target_item_category']:
        raise ValueError(f'Unexpected field order: {names}')
    blocks = list(model.blocks) if hasattr(model, 'blocks') else [model.loop_block] * 3
    states = []

    def observe(module, args, kwargs, result):
        states.append((result, kwargs))

    hooks = [block.register_forward_hook(observe, with_kwargs=True) for block in dict.fromkeys(blocks)]
    try:
        result = dict(zip(EXITS, model.predict_all_loops(batch), strict=True))
    finally:
        for hook in hooks:
            hook.remove()
    if len(states) != 3:
        raise RuntimeError('Expected exactly three middle block calls')
    kwargs = states[2][1]
    pad = kwargs['key_padding_mask']
    n = len(names)
    field = torch.arange(pad.size(1), device=pad.device) - (pad.size(1) - n)
    for index, role in enumerate(ROLES):
        freeze = ((field < 0) if role == 'sequence' else (field == index))[None, :, None, None]
        for d in (1, 2):
            # At step d+1 the other positions still saw the unmodified state at d.
            held = states[d-1][0]
            h = torch.where(freeze, held, states[d][0])
            if d == 1:
                # Block 3 must read the intervened state, including in StackCTR.
                h = torch.where(freeze, held, blocks[2](h, **kwargs))
            result[f'{role}@{d}'] = model._exit_and_predict(h, ~pad, pad, n)
    return result


@torch.inference_mode()
def predict(model, data, ids, batch_size):
    model.eval()
    device = next(model.parameters()).device
    order = np.argsort(data.lengths[ids], kind='stable')
    scores = np.empty((len(ids), len(COLUMNS)), np.float32)
    for start in range(0, len(ids), batch_size):
        loc = order[start:start+batch_size]
        batch = data.batch(ids[loc], device=device)
        del batch['labels']
        out = variants(model, batch)
        if not start:
            torch.testing.assert_close(out['exit3'], model(batch), rtol=1e-5, atol=1e-5)
        scores[loc] = torch.stack([out[k] for k in COLUMNS], dim=1).cpu().numpy()
    if not np.isfinite(scores).all():
        raise FloatingPointError('Invalid test logits')
    return scores


def panel(data, ids):
    x = data.x[ids]
    return Panel(x[:, 3], x[:, 0])


def measure(test_panel, scores):
    if scores.shape != (test_panel.info['rows'], len(COLUMNS)):
        raise ValueError('Wrong score shape')
    return {key: test_panel.compute(scores[:, j]) for j, key in enumerate(COLUMNS)}


def subtract(a, b):
    # Subtract both the estimate and its per-user influence, keeping the pairing.
    return tuple({key: x[key]-y[key] for key in x} for x, y in zip(a, b, strict=True))


def comparisons(arms):
    """Return ordered pairs of estimates, including differences of stop gains."""
    for metric in COLUMNS:
        values = {name: (subtract(row[metric], row['exit3']) if metric in STOPS else row[metric])
                  for name, row in arms.items()}
        for objective in ('last', 'multi'):
            yield metric, f'loop-stack_{objective}', values['loop_'+objective], values['stack_'+objective]
        for arch in ('loop', 'stack'):
            yield metric, f'multi-last_{arch}', values[arch+'_multi'], values[arch+'_last']
        yield (metric, 'interaction',
               subtract(values['loop_multi'], values['stack_multi']),
               subtract(values['loop_last'], values['stack_last']))


def summarize(test_panel, scores):
    measures = measure(test_panel, scores)
    return dict(test=test_panel.info,
                scores={k: m[0] for k, m in measures.items()},
                stop_minus_exit3={k: contrast(measures[k], measures['exit3']) for k in STOPS})
