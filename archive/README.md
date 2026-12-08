# Original weekly scripts

Kept unchanged (apart from one import name) as a record of how the work
progressed. The maintained versions live in `src/gwsurrogate/`.

| File | What it was |
|---|---|
| `week2_dual_decoder_64d.py` | Week 2: first dual-decoder CNN (64-D latent, raw units, trained on all 5,175 samples for 100 epochs). Produced `weights/dual_decoder_64d.pth`. |
| `test_inverse.py` | Week 2: first inverse test - 1,500 Adam steps on a random latent vector for one sample. With a random start the head misfit stays large (about 1.4 m^2); see the main README. |
| `week2_training_loop_with_validation.py` | Week 2/3: training loop fragment with validation split, ReduceLROnPlateau and the 1e-5 head-MSE stopping target. Not standalone - it was pasted into the notebook. |
