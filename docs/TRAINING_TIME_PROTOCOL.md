# Training and search time

Fixed on 27 December 2026, before any measurement. Script: `scripts/measure_training.py`. Every other experiment is paused.
One process, one CPU thread, Apple M4 Pro. No test label is read; no accuracy is reported.

1. **Final training.** Each method trains its selected model once per timing seed (200 epochs at most, patience 50), in its own process,
   which also gives the peak memory. Baselines use their tuned settings. Our method uses the architecture selected for that seed;
   saved files hold no edge mask, so it trains on the cosine forest filled to the same edge count. Three seeds, and one on Flickr.
2. **Selecting a model.** Time for 40 validation evaluations: the first 40 tuning trials of each baseline and a 40-candidate
   repaired joint search (60 epochs at most, patience 15). Cora and CiteSeer; on PubMed, 10 evaluations. Flickr is left out for time.
3. **UGS.** One pruning round of the edge-list port of the official code (200 + 200 epochs) on Cora, CiteSeer, and PubMed. The full method has seven rounds.

Training stops early, so epochs differ between models. Times are descriptive and are not tested.
