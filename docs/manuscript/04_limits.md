## Scope and limitations

The tests and diagnostic plots exercise particular synthetic fixtures.
Perception evaluates the likelihood at the belief mean rather than
integrating over the belief. In planning, finitely many cubature points
approximate moments through potentially nonlinear models. The information
proxy keeps only marginal predictive variances and assumes a Gaussian
observation noise scale; it does not account for correlations among
observation dimensions or redundancy across timesteps. It is not exact
information gain or a measured reduction in posterior uncertainty.
The planner refines a distribution over actions repeated across a horizon,
rather than optimizing arbitrary action sequences.

The validators check objective arithmetic and behavior on seeded CPU
fixtures. They do not show that the transition or observation models were
learned, that their predictions are calibrated, or that a lower objective
improves task performance. The archived episode documents what the
software recorded on that trajectory. Generalization to new environments,
performance across devices, and scientific claims about biological
cognition require separate studies.
