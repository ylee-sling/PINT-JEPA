"""Checkpoint selection on the validation years (v3).

A training run validates at fixed intervals on a fixed validation set.  `Best` keeps a CPU copy of the weights with the
lowest validation loss among the checks offered to it.  `finish` writes the files of a finished run:

  model.pt        the SELECTED checkpoint -- the only file later stages read
                  (select=best: lowest validation loss;  select=last: the final step, which is what v2 always saved)
  model_last.pt   the final-step weights, kept only when model.pt is not the final step

and returns the selection record that is stored in the run's config.json (rule, criterion, selected / best / final step
and their validation losses).  The test years play no part in the selection.
"""
import os, math
import torch
from config import C


class Best:
    """Lowest validation loss seen so far and a CPU copy of the weights that produced it."""

    def __init__(self):
        self.step, self.val, self.state, self.info, self.first = None, None, None, {}, None

    def offer(self, step, val, module, **info):
        """Keep `module`'s weights if `val` is finite and strictly lower than every value offered before (ties keep the
        earlier checkpoint).  -> True if the weights were kept."""
        val = float(val)
        if self.first is None:
            self.first = int(step)                                # the first check that was eligible for selection
        if not math.isfinite(val) or (self.val is not None and val >= self.val):
            return False
        self.step, self.val, self.info = int(step), val, dict(info)
        self.state = {k: v.detach().to("cpu", copy=True) for k, v in module.state_dict().items()}
        return True


def finish(out, module, best, last_step, last_val, criterion, tag, rule=None, drop=(), **extra):
    """Write model.pt (and model_last.pt if it differs) for a finished run in folder `out`; delete the files in `drop`
    (crash-insurance checkpoints).  `module` holds the final-step weights.  -> selection record (dict)."""
    rule = rule or C.select
    assert rule in ("best", "last")
    last_state = {k: v.detach().to("cpu", copy=True) for k, v in module.state_dict().items()}
    use_best = rule == "best" and best.state is not None and best.step != last_step
    f_model, f_last = os.path.join(out, "model.pt"), os.path.join(out, "model_last.pt")
    torch.save(best.state if use_best else last_state, f_model)
    if use_best:
        torch.save(last_state, f_last)
    elif os.path.exists(f_last):
        os.remove(f_last)                                         # left over from an earlier run in the same folder
    for f in drop:
        if os.path.exists(f):
            os.remove(f)
    fin = lambda x: None if x is None or not math.isfinite(float(x)) else float(x)
    rec = dict(rule=rule, criterion=criterion, selected_step=int(best.step if use_best else last_step), selected_val=fin(best.val if use_best else last_val),
               best_step=best.step, best_val=fin(best.val), last_step=int(last_step), last_val=fin(last_val), first_candidate_step=best.first, **extra)
    f4 = lambda x: "n/a" if x is None else f"{x:.4f}"
    print(f"[{tag}] checkpoint selection (select={rule}): model.pt = step {rec['selected_step']} of {last_step + 1}, {criterion} {f4(rec['selected_val'])}"
          f"   | lowest {f4(rec['best_val'])} at step {rec['best_step']} | final step {f4(rec['last_val'])}", flush=True)
    if best.step == 0 and best.state is not None and last_step > 0:
        print(f"[{tag}] WARNING: the lowest {criterion} is the one at step 0. On the validation years, training never improved on the "
              f"initial model{'' if use_best else ' (select=last keeps the final step anyway)'}.", flush=True)
    elif best.state is not None and best.step == best.first and best.step != last_step:
        print(f"[{tag}] NOTE: the lowest {criterion} is at the first eligible check (step {best.step}); it rises from there to the final step. "
              f"The step budget is probably too long.", flush=True)
    return rec
