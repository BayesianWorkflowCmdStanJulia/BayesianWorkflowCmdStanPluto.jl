### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 29030437-7838-4449-9a08-da08ba0df8a4
using Pkg

# ╔═╡ f5f9937b-1e7b-4c09-852a-772dcb97a288
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 8d5b88b8-2a13-4b34-80fe-91119867d306
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 5b8288f8-d6bc-472f-af63-2e0cf4fa67b3
md" ## Chapter 23.4-23.5 - Debugging a model, World Cup football: the role of the prior rankings and a discrete-data model."

# ╔═╡ aee69cc7-d103-49e3-83d9-707248609b7f
md" ##### Set page layout for notebook."

# ╔═╡ 69df2681-a978-4b21-b8e1-d51f056cedd8
notebook_layout()

# ╔═╡ 60186fee-6edd-4434-b188-38e78f382994
md"""
Sections 23.4 and 23.5 of the book: the corrected model without the prior rankings (``b = 0``), and discrete-data models for the score differentials, a latent continuous outcome rounded to the nearest integer, with the latent values as parameters or integrated out.
"""

# ╔═╡ a9d68ce4-a457-4300-92d5-97db8cdd4d9f
begin
	powerindex = CSV.read(bw_datadir("world_cup", "soccerpowerindex.csv"), DataFrame)
	teamnames = powerindex.team                    # in order of the prior ranking, Brazil first
	prior_score = let s = reverse(Float64.(powerindex.index)); (s .- mean(s)) ./ std(s) ./ 2 end
	games = CSV.read(bw_datadir("world_cup", "worldcup2014.csv"), DataFrame)
	team_1 = [findfirst(==(t), teamnames) for t in games.team1]
	team_2 = [findfirst(==(t), teamnames) for t in games.team2]
	gamenames = ["$(teamnames[team_1[i]]) vs. $(teamnames[team_2[i]])" for i in 1:nrow(games)]
	dif = games.score1 .- games.score2
	wc_data = (N_teams = length(teamnames), N_games = nrow(games), prior_score = prior_score,
		team_1 = team_1, team_2 = team_2, score_1 = games.score1, score_2 = games.score2, df = 7)
	(teams = wc_data.N_teams, games = wc_data.N_games, prior_score_range = extrema(prior_score))
end

# ╔═╡ 20211181-975a-45b0-ac17-4b087d6658ca
begin
	draws(post, name, n) = Matrix(post[:, ["$name.$i" for i in 1:n]])
	# team abilities, mean ± 1 sd, teams in order of the prior ranking from the top
	function abilities!(ax, post)
		A = draws(post, "a", length(teamnames))
		m, s = vec(mean(A; dims = 1)), vec(std(A; dims = 1))
		J = length(m)
		rangebars!(ax, J:-1:1, m .- s, m .+ s; direction = :x, color = :steelblue)
		scatter!(ax, m, J:-1:1; color = :steelblue, markersize = 6)
		ax.yticks = (J:-1:1, teamnames)
		ax
	end
	# game outcomes and the 95% posterior predictive intervals, games in time order from the top
	function ppc_games!(ax, yrep, y)
		n = length(y)
		lo = [quantile(c, 0.025) for c in eachcol(yrep)]
		hi = [quantile(c, 0.975) for c in eachcol(yrep)]
		rangebars!(ax, n:-1:1, lo, hi; direction = :x, color = (:steelblue, 0.6), linewidth = 2)
		scatter!(ax, y, n:-1:1; color = :black, markersize = 6)
		ax.yticks = (n:-1:1, gamenames)
		ax.yticklabelsize = 8
		mean(lo .<= y .<= hi)
	end
	wc_summary(fit, vars) = filter(r -> r.name in vars, fit_summary(fit))[:, [:name, :Mean, :StdDev, :R_hat, :ESS_bulk]]
end;

# ╔═╡ 39f72994-e805-4539-8cb1-9f36ba232080
stan_fixed = "
/* The error in the transformed data block has been fixed */
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
  real df;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
  vector[N_games] sqrt_dif;
  for (i in 1:N_games){
    sqrt_dif[i] = 2 * (step(dif[i]) - 0.5) * sqrt(abs(dif[i]));
  }
}
parameters {
  vector[N_teams] alpha;
  real b;
  real<lower=0> sigma_a;
  real<lower=0> sigma_y;
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_y ~ normal(0, 1);
  sqrt_dif ~ student_t(df, a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] y_rep_original_scale;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    y_rep[n] = student_t_rng(df, a[team_1[n]] - a[team_2[n]], sigma_y);
  }
  y_rep_original_scale = y_rep .* abs(y_rep);
}
";

# ╔═╡ 7f4205d2-41d5-4283-86c8-dcc47086738f
md"
### The role of the prior team rankings

The same model with ``b`` moved to the data block and set to 0:
"

# ╔═╡ e8a1c121-4cc9-4da7-89ab-3c3bf01c74d2
stan_no_prior = "
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
  real df;
  real b;  // To remove the prior score in the model, just set b=0 when running this program.
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
  vector[N_games] sqrt_dif;
  for (i in 1:N_games){
    sqrt_dif[i] = 2 * (step(dif[i]) - 0.5) * sqrt(abs(dif[i]));
  }
}
parameters {
  vector[N_teams] alpha;
  real<lower=0> sigma_a;
  real<lower=0> sigma_y;
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_y ~ normal(0, 1);
  sqrt_dif ~ student_t(df, a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    log_lik[n] = student_t_lpdf(sqrt_dif[n] | df, a[team_1[n]] - a[team_2[n]], sigma_y);
  }
}
";

# ╔═╡ 760af2e6-6b62-44aa-a6bc-d6e24b8b41b5
begin
	post_3 = posterior_df(stan(StanModel("worldcup_fixed", stan_fixed), Sample(); data = wc_data, seed = 1))
	post_3_no_prior = posterior_df(stan(StanModel("worldcup_no_prior", stan_no_prior), Sample(); data = merge(wc_data, (b = 0.0,)), seed = 1))
end;

# ╔═╡ 4441f832-ffd2-4ffb-9b18-ee8199f02e61
md" #### Figure 23.6: team abilities from the model that ignores the prior ranking (left) and from the full model (right)."

# ╔═╡ 4c9bb3e7-86ec-41b0-aebb-21c0457a1ea3
let f = Figure(; size = (1100, 700))
	abilities!(Axis(f[1, 1]; title = "Model without prior rankings"), post_3_no_prior)
	abilities!(Axis(f[1, 2]; title = "Model with prior rankings"), post_3)
	linkxaxes!(f.content[1], f.content[2])
	f
end

# ╔═╡ 138c6016-1d96-4fc9-ac2e-748001ed332f
md"
Roughly similar, but much noisier. The prior rankings help, and the coefficient ``b`` is estimated from the data: had the worse-ranked teams done better, ``b`` would have been negative.

The LOO comparison: `worldcup_fixed.stan` declares `log_lik` but does not compute it, so the pointwise ``t_7`` log densities of the signed square roots are computed here from the draws.
"

# ╔═╡ 5e6bfba9-10fb-4b96-a034-7819837299fe
begin
	sqrt_dif = sign.(dif) .* sqrt.(abs.(dif))
	function loglik_t(post)
		A = draws(post, "a", 32)
		[logpdf(TDist(7), (sqrt_dif[i] - (A[s, team_1[i]] - A[s, team_2[i]])) / post.sigma_y[s]) - log(post.sigma_y[s])
			for s in 1:nrow(post), i in 1:64]
	end
	ll_no_prior = Matrix(post_3_no_prior[:, ["log_lik.$i" for i in 1:64]])
	(max_abs_diff_with_stan_log_lik = maximum(abs.(loglik_t(post_3_no_prior) .- ll_no_prior)),
	 comparison = loo_compare(["with prior rankings" => psisloo(loglik_t(post_3))[2], "without prior rankings" => psisloo(ll_no_prior)[2]]))
end

# ╔═╡ b73d3086-94bd-4608-9185-2adcb3c8855f
md"
The model including the prior rankings predicts better, as the book says (it gives no numbers).

### A discrete-data model with a latent continuous outcome

The score differential is a latent normal value rounded to the nearest integer:

```math
z_i \sim \text{normal}(a_{j_1[i]} - a_{j_2[i]}, \sigma_z), \qquad y_i = \text{round}(z_i).
```

The likelihood is a box function, coded as bounds on the latent `z`:
"

# ╔═╡ 62ed0c7e-d88a-47da-9b9b-a4b3dabc16e5
stan_discrete_z = "
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
  real df;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
}
parameters {
  vector[N_teams] alpha;
  real b;
  real<lower=0> sigma_a;
  real<lower=0> sigma_z;
  vector<lower=dif-0.5, upper=dif+0.5>[N_games] z;
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_z ~ normal(0, 1);
  z ~ normal(a[team_1] - a[team_2], sigma_z);
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] z_rep;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    z_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_z);
    y_rep[n] = round(z_rep[n]);
    log_lik[n] = log_diff_exp(normal_lcdf(dif[n]+0.5 | a[team_1[n]] - a[team_2[n]], sigma_z), normal_lcdf(dif[n]-0.5 | a[team_1[n]] - a[team_2[n]], sigma_z));
  }
}
";

# ╔═╡ dbb64bd8-cd3a-4839-a299-f8c5b2089d27
md"
Or with the latent values integrated out, ``\Pr(y_i) = \Phi(y_i + 0.5) - \Phi(y_i - 0.5)`` with `log_diff_exp` and `normal_lcdf`:
"

# ╔═╡ 65d8867d-ceb9-4fee-a634-b719ee826ee5
stan_discrete = "
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
}
parameters {
  vector[N_teams] alpha;
  real b;
  real<lower=0> sigma_a;
  real<lower=0> sigma_z;
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_z ~ normal(0, 1);
  for (n in 1:N_games) {
    target += log_diff_exp(normal_lcdf(dif[n]+0.5 | a[team_1[n]] - a[team_2[n]], sigma_z),
                           normal_lcdf(dif[n]-0.5 | a[team_1[n]] - a[team_2[n]], sigma_z));
  }
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] z_rep;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    z_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_z);
    y_rep[n] = round(z_rep[n]);
    log_lik[n] = log_diff_exp(normal_lcdf(dif[n]+0.5 | a[team_1[n]] - a[team_2[n]], sigma_z), normal_lcdf(dif[n]-0.5 | a[team_1[n]] - a[team_2[n]], sigma_z));
  }
}
";

# ╔═╡ 3623214a-f1d8-4182-906d-12d75422cb53
md" And the continuous normal model for the score differentials (with the discrete `log_lik`, used in notebook 23.03):"

# ╔═╡ 63d7b56a-56a8-4b9d-ba65-b84489550b72
stan_continuous = "
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
}
parameters {
  vector[N_teams] alpha;     // latent team abilities
  real b;                    // prior weight
  real<lower=0> sigma_a;     // scale of ability prior distribution
  real<lower=0> sigma_y;     // scale of score difference distribution
}
transformed parameters {
  // team abilities as weighted sum of prior score and latent team ability
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_y ~ normal(0, 1);
  dif ~ normal(a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    y_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_y);
    log_lik[n] = log_diff_exp(normal_lcdf(dif[n]+0.5 | a[team_1[n]] - a[team_2[n]], sigma_y), normal_lcdf(dif[n]-0.5 | a[team_1[n]] - a[team_2[n]], sigma_y));
  }
}
";

# ╔═╡ 2e742125-0bec-4abf-83d9-234e65ddc7a0
begin
	vars = ["a[1]", "a[32]", "b", "sigma_a", "sigma_z", "sigma_y"]
	fit_discr_z = stan(StanModel("worldcup_discrete_z", stan_discrete_z), Sample(); data = wc_data, seed = 1)
	fit_discr = stan(StanModel("worldcup_discrete", stan_discrete), Sample(); data = wc_data, seed = 1)
	fit_cont = stan(StanModel("worldcup_continuous", stan_continuous), Sample(); data = wc_data, seed = 1)
	(discrete_latent_z = wc_summary(fit_discr_z, vars), discrete_integrated = wc_summary(fit_discr, vars), continuous = wc_summary(fit_cont, vars))
end

# ╔═╡ f6683a61-4138-42ec-ac26-3a16066ea95b
md"
The book: discrete ``a_1 = 0.50``, ``a_{32} = -1.0``, ``b = 1.1``, ``\sigma_a = 0.49``, ``\sigma_z = 1.5``; continuous the same with ``\sigma_y = 1.5``. The results are essentially the same, and the latent-variable and integrated versions agree up to Monte Carlo variation.

Why? With the midpoint rule, ``\int_{y_i - 0.5}^{y_i + 0.5} p(z_i \mid \cdot) \, dz_i \approx p(y_i \mid \cdot)``, exactly the term of the continuous model. With ``\sigma \approx 1.5`` large compared to the rounding interval of 1, the midpoint rule is accurate.
"

# ╔═╡ Cell order:
# ╠═29030437-7838-4449-9a08-da08ba0df8a4
# ╠═f5f9937b-1e7b-4c09-852a-772dcb97a288
# ╠═8d5b88b8-2a13-4b34-80fe-91119867d306
# ╟─5b8288f8-d6bc-472f-af63-2e0cf4fa67b3
# ╟─aee69cc7-d103-49e3-83d9-707248609b7f
# ╠═69df2681-a978-4b21-b8e1-d51f056cedd8
# ╟─60186fee-6edd-4434-b188-38e78f382994
# ╠═a9d68ce4-a457-4300-92d5-97db8cdd4d9f
# ╠═20211181-975a-45b0-ac17-4b087d6658ca
# ╠═39f72994-e805-4539-8cb1-9f36ba232080
# ╟─7f4205d2-41d5-4283-86c8-dcc47086738f
# ╠═e8a1c121-4cc9-4da7-89ab-3c3bf01c74d2
# ╠═760af2e6-6b62-44aa-a6bc-d6e24b8b41b5
# ╟─4441f832-ffd2-4ffb-9b18-ee8199f02e61
# ╠═4c9bb3e7-86ec-41b0-aebb-21c0457a1ea3
# ╟─138c6016-1d96-4fc9-ac2e-748001ed332f
# ╠═5e6bfba9-10fb-4b96-a034-7819837299fe
# ╟─b73d3086-94bd-4608-9185-2adcb3c8855f
# ╠═62ed0c7e-d88a-47da-9b9b-a4b3dabc16e5
# ╟─dbb64bd8-cd3a-4839-a299-f8c5b2089d27
# ╠═65d8867d-ceb9-4fee-a634-b719ee826ee5
# ╟─3623214a-f1d8-4182-906d-12d75422cb53
# ╠═63d7b56a-56a8-4b9d-ba65-b84489550b72
# ╠═2e742125-0bec-4abf-83d9-234e65ddc7a0
# ╟─f6683a61-4138-42ec-ac26-3a16066ea95b
