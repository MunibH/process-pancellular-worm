"""Kinematics of the worm body and how they relate to the 5-HT sensor signal (notebook 16).

Two movement amounts (0-1), both from the 20 Hz NIR centreline (``<dataset>/nir/nir_rez.h5``) resampled at fixed µm
from the nose (``posture.resample_arc``; frames where that stretch is short or touches the image edge are excluded):

* P(move) = posture velocity v_posture(t) = sqrt(sum_i (d alpha_i / dt)^2), alpha_i = eigenworm amplitudes in a basis
  shared by every worm (``basis``), despiked and differentiated at 20 Hz (``posture``), rescaled 0 (this worm's
  still floor) - 1 (its vigorous movement) (``movement``);
* P(move_head) = the head shape velocity (RMS d theta/dt over the first ``kin.head_um``), rescaled the same way;
* P(speed) = the NIR speed rescaled the same way, and P(move_all) = max(P(move), P(speed)): any movement, shape or
  travel.

Behaviour episodes defined from the raw measures (still, head only, slow reverse, ...; ``catalog``) check them,
with figures, video frames, lab-frame tracks and movies (``figures_catalog``).

Then: correlation and lagged correlation of the global signal S with both (``relate``) and the cross-correlation of
S with every A-P position of the kymograph (``apxcorr``). Figures in ``figures``; parameters in ``config``.

Pipeline (heavy reads go through Slurm, see ``run_kinematics``):

    g5ht-analysis slurm kinematics --chain              # extract (one task per worm) -> basis (one job)
    -> cache/kinematics/<worm>.npz                      # 20 Hz angles, speed, curvature, clocks
    -> cache/kinematics/eigenworms.npz                  # pooled eigenworm basis

    from g5ht_analysis.kinematics import config as C, data as KD
    d = KD.load(C.Config().with_(load=dict(worm='worm001')))     # global1d Data + kinematic columns in d.D
    kin = d.extra['kin']                                          # the 20 Hz arrays
"""
