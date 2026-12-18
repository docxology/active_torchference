## Free-energy computations

The continuous belief update uses a Gaussian observation model evaluated
at the belief mean $\mu$. Up to an additive constant, the observation
term is $\tfrac12\lambda_o\|o-g(\mu)\|^2$, where $g$ is the observation
model and $\lambda_o$ is `precision_obs`. The complexity term is the KL
divergence from the diagonal Gaussian belief to its diagonal Gaussian
prior, weighted once by the scalar `precision_prior`. The prior's
standard deviation still determines its spread; the scalar weight is
not a second precision for that prior. PyTorch gradients of the sum
update the belief mean and log standard deviation [@torchference].

The planner draws candidate actions from a Gaussian policy and repeats
each action over the finite horizon. Every candidate starts with the
same $2d$ equally weighted cubature points
$\mu \pm \sqrt{d}\,\sigma_i e_i$, where $d$ is the latent dimension,
$\sigma_i$ is the belief standard deviation along axis $e_i$, and
$i=1,\dots,d$. At each horizon step the transition model propagates
each point under the candidate action, and the observation model
produces its prediction. Constructing and propagating these common
points requires no random draws; sampling the candidates still does.

For each candidate and timestep, the predictions give a mean $m$
and per-coordinate population variance $v_j$, using all $2d$ points.
With $\lambda_o$ interpreted as observation noise precision, the
diagonal Gaussian information proxy is
$I=\tfrac12\sum_j \log(1+\lambda_o v_j)$. The goal log likelihood is
$L=-\tfrac12\lambda_o\|o_{\mathrm{goal}}-m\|^2$ up to an additive
constant; it is evaluated at the predictive mean, not averaged across
points. The timestep cost is $-(w_e I+w_p L)$ for the epistemic and
pragmatic weights $w_e$ and $w_p$. For positive weights, greater
estimated information and better goal fit lower cost. The horizon sum
gives each candidate's score, and the mean across candidates is the
gradient objective for updating the policy. The lowest-scoring
candidate is a diagnostic, not the selected action [@torchference].

Deterministic action selection returns the updated policy mean; it
does not make planning deterministic. Stochastic sampling of candidates
and final actions scales Gaussian variance by `temperature`, not
softmax probabilities over candidate scores.
