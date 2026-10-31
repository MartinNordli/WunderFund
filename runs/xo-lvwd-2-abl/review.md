# Review: xo-lvwd-2-abl (verification: ablation of xo-lvwd-2, seed 0, level loss only)

Reviewer verdict: **accept_with_caveat** (valid ablation; the constraint flag is a node artefact). Lesson: L-17.
I launched this run (reviewer verification) from the reviewed exp/xo-lvwd-1 code, 430bc1c.

## Audit checklist
| Check | Finding |
|---|---|
| Idea match | config.json = runs/xo-lvwd-2/config.json with weight_drop 0.25 -> 0.0 and locked_drop 0.1 -> 0.0 only (seed 0, 8 epochs, level_lambda 1.0). launch.log: `env -C wt/xo-lvwd-1` (clean, HEAD 430bc1c = git_ref). |
| Ablation isolates the dropout | With weight_drop 0, GRUBlock.forward returns plain `self.gru(x, h)` (models/gru.py), and locked_drop 0 skips the inter-layer mask. stdout.log has no `_VF.gru` non-contiguous warning (present in xo-lvwd-2 and -1-rs), so the plain cuDNN path ran. The level term is on (training loss 2.87 -> 2.55). |
| Leakage: future / target / outside-train fit | None (same code as xo-lvwd-1). AR(1) constants come from 512 train seqs. Internal val is used only for best-epoch selection. |
| seq_ix / identity | Not used. |
| Label access | No new code. Logs reference only data/dev memmaps and the run dir. |
| Scorer | score.json present: parity 2.2e-5 (tol 2e-3), deterministic true, errors [], artifact 0.84 MB. solution.py is byte-identical to src/solution_innov_fast.py. model.onnx has the same size as xo-lvwd-1's. |
| Constraints | constraints_ok **false**: 74.4 us/row, projected 4104 s. **Node artefact**: timed on a shared Xeon 6248R (load ~21), not the calibrated Xeon 8470. The graph is the same as xo-lvwd-1's (30.8 us/row, ok). Not counted against the recipe. |

## Results
- search 0.43336 (t0 0.42914, t1 0.43757), masked 0.5557, best epoch 6 (val 0.4342, falling to 0.4313 at epochs 7-8).
- vs xo-lvwd-2 (the scorer's parent, = this config + dropout): **-0.0056, CI [-0.0094, -0.0022]**, gain_norm -4.9.
  Per unit, the dropout's share is +0.0034 / -0.0002 / +0.0081 / +0.0082 (0.125/0.241/0.469/0.657). The gain sits in
  the large units, where cons-ep6-2's 6-epoch schedule also lifts s0 (+0.0059 / +0.0034 at 0.469/0.657).
- vs rev-xo-s0 (same seed, 8 epochs, no level loss, best epoch 5): **-0.0004 / masked -0.0001**. The level loss alone at
  8 epochs gives nothing. vs cons-ep6-2 (s0, 6 epochs, no level loss): -0.0039.
- Unit 0.241 is +0.0049 vs rev-xo-s0, as in every level-loss run (L-17). The other units are -0.0028 / +0.0002 / -0.0038.
- Reading: the level loss alone does not escape the weak 8-epoch selection. It peaks at epoch 6, mid-LR (~1/6 of peak),
  and val falls afterwards. The s0 gain of xo-lvwd-2 needed the dropout, which kept val rising to the annealed epoch 8,
  i.e. the L-13 late-checkpoint effect. The level loss's own small gain shows only at an annealed checkpoint
  (cons-level-1/-2/-3 at 6 epochs: +0.0011 / +0.0005 / +0.0006; masked +0.0014 / +0.0009 / +0.0021).
- Consequence for the default recipe (L-17): 6 epochs + level loss. The 8-epoch dropout stack buys the late checkpoint
  that 6 epochs already gives for 24% less training time.
