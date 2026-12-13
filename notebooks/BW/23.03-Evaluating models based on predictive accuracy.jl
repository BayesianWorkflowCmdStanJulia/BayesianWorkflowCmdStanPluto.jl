### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ ee63c5bf-d2db-4862-a948-ecc1b139d45f
using Pkg

# ╔═╡ 46498a81-a175-4fec-9066-81a78a308118
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ d7cc8133-a7ec-4c15-b56d-e7b733ec8a13
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, data and CmdStan.jl
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 912fb857-88f6-4286-9aba-b4e7a025fa7f
md" ## Chapter 23.6 - Debugging a model, World Cup football: evaluating models based on predictive accuracy."

# ╔═╡ 1764a7c6-518b-4edb-90c8-9aeb18530c0a
md" ##### Set page layout for notebook."

# ╔═╡ c9e499cf-b4de-4cfe-9603-c5d3519ded47
notebook_layout()

# ╔═╡ dac393cc-e86f-4478-bfb8-5647bca6517d
md"""
Section 23.6 of the book: comparing continuous and discrete models with PSIS-LOO, which needs comparable log scores (probabilities, approximated for continuous models by the midpoint rule or by integrating over the rounding interval, with the Jacobian for the square-root models), the interpretable mean predictive probability of the discrete models, and Poisson models.
"""

# ╔═╡ b9ecd275-1e64-45a8-b41a-a9d0a58c4d05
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

# ╔═╡ 36935cf7-08ca-4db2-90a6-fe31eda3983f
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

# ╔═╡ 0e28829a-8232-44ae-a5e1-670a8bf66dd5
begin
	loo_of(fit) = psisloo(Matrix(posterior_df(fit)[:, ["log_lik.$i" for i in 1:64]]))
	fitwc(name, src; kw...) = stan(StanModel("worldcup_" * name, src), Sample(; kw...); data = wc_data, seed = 1)
end;

# ╔═╡ 5437896f-85af-416b-9af2-9bbc45ad6865
md"
### Comparing discrete and continuous models

The discrete model (notebook 23.02), the continuous normal model with `log_lik` the density at the observed differential (midpoint rule), and the continuous model with `log_lik` integrated over the rounding interval:
"

# ╔═╡ df2b2034-ff14-4a52-8c57-2deba4a28217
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

# ╔═╡ d3cd81f1-994c-410e-ac3f-12ee8b5c9790
stan_continuous_midpoint_ll = "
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
  dif ~ normal(a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    y_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_y);
    log_lik[n] = normal_lpdf(dif[n] | a[team_1[n]] - a[team_2[n]], sigma_y);
  }
}
";

# ╔═╡ 89c740f2-1661-4087-96eb-ff5ecd52da1b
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

# ╔═╡ 9a3aa791-8bb3-4333-ac0c-fdf5faf6e3f3
md"
The square-root models: continuous with the density of the signed square root as `log_lik` (no Jacobian), continuous with `log_lik` integrated over the rounding interval on the original scale including the Jacobian (with `integrate_1d`), and discrete with the same integral in the likelihood:
"

# ╔═╡ b253b1ab-050b-4b7e-bb28-dd8c269dcc55
stan_sqrt_continuous_nojacobian = "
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
  sqrt_dif ~ normal(a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] y_rep_original_scale;
  vector[N_games] log_lik;
  real lprior;
  for (n in 1:N_games) {
    y_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_y);
    log_lik[n] = normal_lpdf(sqrt_dif[n] | a[team_1[n]] - a[team_2[n]], sigma_y);
  }
  y_rep_original_scale = y_rep .* abs(y_rep);
  lprior = normal_lpdf(b | 0, 1) +
           normal_lpdf(sigma_a | 0, 1) +
           normal_lpdf(sigma_y | 0, 1);
  real round15 = round(1.5);
  real round25 = round(2.5);
}
";

# ╔═╡ 7f507d57-09da-4f15-81d1-f84fe067477b
stan_sqrt_continuous = "
/* The error in the transformed data block has been fixed */
functions {
  real integrand(real z, real notused, array[] real theta,
               array[] real X_i, array[] int y_i) {
    real sigma_y = theta[1];
    real a_diff = theta[2];
    real sqrt_z = 2 * (step(z) - 0.5) * sqrt(abs(z));
    real p = exp(normal_lpdf(sqrt_z | a_diff, sigma_y) - log(abs(z))/2 -log(2));
    return (is_inf(p) || is_nan(p)) ? 0 : p;
  }
}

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
  sqrt_dif ~ normal(a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] y_rep_original_scale;
  vector[N_games] log_lik;
  real lprior;
  for (n in 1:N_games) {
    y_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_y);
    log_lik[n] = (dif[n] == 0)
    ? log(integrate_1d(integrand,
                              -0.5,
                              0,
                              append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-6) +
	  integrate_1d(integrand,
                              0,
                              0.5,
                              append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-6))
    : log(integrate_1d(integrand,
                              dif[n]-0.5,
                              dif[n]+0.5,
                              append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-6));
  }
  y_rep_original_scale = y_rep .* abs(y_rep);
  lprior = normal_lpdf(b | 0, 1) +
           normal_lpdf(sigma_a | 0, 1) +
           normal_lpdf(sigma_y | 0, 1);
}
";

# ╔═╡ aae5560c-2574-48d5-bf75-a703a6efc1c9
stan_sqrt_discrete = "
/* The error in the transformed data block has been fixed */
functions {
  real integrand(real z, real notused, array[] real theta,
               array[] real X_i, array[] int y_i) {
    real sigma_y = theta[1];
    real a_diff = theta[2];
    real sqrt_z = 2 * (step(z) - 0.5) * sqrt(abs(z));
    real p = exp(normal_lpdf(sqrt_z | a_diff, sigma_y) - log(abs(z))/2 -log(2));
    return (is_inf(p) || is_nan(p)) ? 0 : p;
  }
}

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
  for (n in 1:N_games) {
    target += (dif[n] == 0)
    ? log(integrate_1d(integrand,
                              -0.5,
                              0,
                              append_array(append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}), {df}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-5) +
	  integrate_1d(integrand,
                              0,
                              0.5,
                              append_array(append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}), {df}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-5))
    : log(integrate_1d(integrand,
                              dif[n]-0.5,
                              dif[n]+0.5,
                              append_array(append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}), {df}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-5));
//			      integrate_1d_reltol));
  }
  
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] y_rep_original_scale;
  vector[N_games] log_lik;
  real lprior;
  for (n in 1:N_games) {
    y_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_y);
    // log_lik[n] = student_t_lpdf(sqrt_dif[n] | df, a[team_1[n]] - a[team_2[n]], sigma_y) + (dif[n]==0 ? 0 : -log(abs(dif[n]))/2 -log(2));
    log_lik[n] = (dif[n] == 0)
    ? log(integrate_1d(integrand,
                              -0.5,
                              0,
                              append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-6) +
	  integrate_1d(integrand,
                              0,
                              0.5,
                              append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-6))
    : log(integrate_1d(integrand,
                              dif[n]-0.5,
                              dif[n]+0.5,
                              append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-6));
//			      integrate_1d_reltol));
  }
  y_rep_original_scale = y_rep .* abs(y_rep);
  lprior = normal_lpdf(b | 0, 1) +
           normal_lpdf(sigma_a | 0, 1) +
           normal_lpdf(sigma_y | 0, 1);
}
";

# ╔═╡ faef670d-c28e-4ac0-87ea-b1b9fed7f647
begin
	fit_discr = fitwc("discrete", stan_discrete)
	fit_cont_midp = fitwc("continuous_midpoint_ll", stan_continuous_midpoint_ll)
	fit_cont = fitwc("continuous", stan_continuous)
	fit_sqrt_cont_noj = fitwc("sqrt_continuous_nojacobian", stan_sqrt_continuous_nojacobian)
	fit_sqrt_cont = fitwc("sqrt_continuous", stan_sqrt_continuous)
	# integrate_1d in the generated quantities can throw, which ends a chain (it does on Linux): keep the result anyway
	t_sqrt_discr = @elapsed fit_sqrt_discr = stan(StanModel("worldcup_sqrt_discrete", stan_sqrt_discrete), Sample();
		data = wc_data, seed = 1, throw_on_error = false)
	loos = Dict(n => loo_of(f) for (n, f) in ["discr" => fit_discr, "cont_midp" => fit_cont_midp, "cont" => fit_cont,
		"sqrt_cont_noj" => fit_sqrt_cont_noj, "sqrt_cont" => fit_sqrt_cont, "sqrt_discr" => fit_sqrt_discr])
	(sqrt_discrete_seconds = round(t_sqrt_discr), sqrt_discrete_cmdstan_success = success(fit_sqrt_discr), max_k = Dict(n => round(maximum(l[3]); digits = 2) for (n, l) in loos))
end

# ╔═╡ 2238d0a5-26d5-41d9-99d7-5a68c489fe17
md" Without the Jacobian and the integration over the rounding interval the comparison favors the square-root model:"

# ╔═╡ 56e49c25-fb2a-43f3-a501-1f413d405a7a
loo_compare(["Continuous, normal, sqrt diff, midpoint log_lik, no Jacobian" => loos["sqrt_cont_noj"][2],
	"Continuous, normal, diff, midpoint log_lik" => loos["cont_midp"][2]])

# ╔═╡ 541b9ca1-8fa8-415c-b00f-d9526cfc888d
md" The book: ``-31.9`` (se 4.7) for the model on the original scale. With proper `log_lik` computations:"

# ╔═╡ 53c5d850-6bc2-4b85-aa95-b45e57635520
loo_compare(["Continuous, normal, diff, proper log_lik" => loos["cont"][2],
	"Discrete, latent normal, diff, proper log_lik" => loos["discr"][2],
	"Continuous, normal, sqrt diff, proper log_lik, Jacobian" => loos["sqrt_cont"][2],
	"Discrete, latent normal, sqrt diff, proper log_lik, Jacobian" => loos["sqrt_discr"][2]])

# ╔═╡ ca756d53-f40a-4374-9a0b-27238f46387f
md"
The book: ``-0.5`` (0.5), ``-7.6`` (5.2) and ``-8.4`` (5.2). Taking the square root makes the predictions worse, and the continuous and discrete models do not differ. The midpoint and integrated `log_lik` of the continuous model on the original scale are nearly the same:
"

# ╔═╡ d99918af-edb7-4eeb-8189-ac92068c50b7
loo_compare(["Discrete model" => loos["discr"][2], "Continuous + midpoint log_lik" => loos["cont_midp"][2], "Continuous model" => loos["cont"][2]])

# ╔═╡ 93f94942-7863-4c54-8041-da5b917e90bd
md"
#### LOO-PIT of the discrete model and the continuous square-root model

Randomized PIT values for discrete predictions, ``\Pr(y^{\text{rep}} < y) + U \Pr(y^{\text{rep}} = y)`` with LOO weights, as ECDF differences with a 95% simultaneous band. The square-root model's continuous replications are rounded to integers on the original scale.
"

# ╔═╡ 9ed40258-b15c-44cf-88ed-c2e99cec47ed
let rng = Xoshiro(2)
	function loo_pit_discrete(yrep, y, ll)
		w = psis_weights(ll)[1]
		[sum(w[:, i] .* (yrep[:, i] .< y[i])) + rand(rng) * sum(w[:, i] .* (yrep[:, i] .== y[i])) for i in eachindex(y)]
	end
	z, lo, hi = pit_ecdf_band(64)
	f = Figure(; size = (1000, 380))
	for (c, (label, fit, yname)) in enumerate([("Discrete, latent normal", fit_discr, "y_rep"), ("Continuous, sqrt diff", fit_sqrt_cont, "y_rep_original_scale")])
		post = posterior_df(fit)
		yrep = round.(draws(post, yname, 64))
		pit = sort(loo_pit_discrete(yrep, dif, draws(post, "log_lik", 64)))
		ax = Axis(f[1, c]; title = label, xlabel = "LOO-PIT", ylabel = "ECDF difference")
		band!(ax, z, lo .- z, hi .- z; color = (:steelblue, 0.25))
		lines!(ax, z, [count(<=(zi), pit) / 64 for zi in z] .- z; color = :black)
	end
	f
end

# ╔═╡ 59e1d3c6-2cd7-49d3-8566-7f54bb9a79b2
md"
### Predictive performance of discrete models

The exponentiated mean pointwise elpd is the geometric mean probability of predicting a left-out score differential exactly. Four discrete models: pooled (no teams, no prior score), hierarchical without prior score, prior score only, and hierarchical with prior score.
"

# ╔═╡ b7ded9d6-52ff-48c4-b19a-e60dd8844521
stan_discrete_pooled = "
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
  real mu_z;
  real<lower=0> sigma_z;
}
model {
  mu_z ~ normal(0, 1);
  sigma_z ~ normal(0, 1);
  for (n in 1:N_games) {
    target += log_diff_exp(normal_lcdf(dif[n]+0.5 | mu_z, sigma_z),
                           normal_lcdf(dif[n]-0.5 | mu_z, sigma_z));
  }
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] z_rep;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    z_rep[n] = normal_rng(mu_z, sigma_z);
    y_rep[n] = round(z_rep[n]);
    log_lik[n] = log_diff_exp(normal_lcdf(dif[n]+0.5 | mu_z, sigma_z), normal_lcdf(dif[n]-0.5 | mu_z, sigma_z));
  }
}
";

# ╔═╡ 235df21d-f284-4f99-801a-1b7e00119f63
stan_discrete_nopower = "
data {
  int N_teams;
  int N_games;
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
  real<lower=0> sigma_a;
  real<lower=0> sigma_z;
}
transformed parameters {
  vector[N_teams] a = sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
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
    real a_dif_n = a[team_1[n]] - a[team_2[n]];
    z_rep[n] = normal_rng(a_dif_n, sigma_z);
    y_rep[n] = round(z_rep[n]);
    log_lik[n] = log_diff_exp(normal_lcdf(dif[n]+0.5 | a_dif_n, sigma_z),
                              normal_lcdf(dif[n]-0.5 | a_dif_n, sigma_z));
  }
}
";

# ╔═╡ c8db0eeb-4055-4204-b0fe-3fde6b7bb01b
stan_discrete_poweronly = "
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
  real b0;
  real b;
  real<lower=0> sigma_z;
}
transformed parameters {
  vector[N_teams] a = b0 + b * prior_score;
}
model {
  b0 ~ normal(0, 1);
  b ~ normal(0, 1);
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

# ╔═╡ 2cbe3fa3-1dac-4e2a-a7f8-70c43fbdb9c6
begin
	loos_d = ["Hier. w power score" => loos["discr"][2],
		"Power score only" => loo_of(fitwc("discrete_poweronly", stan_discrete_poweronly))[2],
		"Hier. w/o power score" => loo_of(fitwc("discrete_nopower", stan_discrete_nopower))[2],
		"Pooled w/o power score" => loo_of(fitwc("discrete_pooled", stan_discrete_pooled))[2]]
	(mean_probability = DataFrame(model = first.(loos_d), probability = [exp(mean(l)) for l in last.(loos_d)]),
	 comparison = loo_compare(loos_d))
end

# ╔═╡ 77ecc30d-79ee-45b0-ae1b-49a9cc35b858
md"
The book: 0.125 for the pooled model, 0.135 hierarchical without prior score, 0.14 with the prior score only, and 0.143 combining both. Some improvement, but much randomness remains in the exact score differential.

### Bivariate Poisson and Poisson difference models

Models for the two scores with attack and defense abilities (bivariate Poisson, with a parameter ``\lambda_3`` for the dependence between the scores, `log_lik` for the score differential) and for the score differential directly (Poisson difference, Skellam):
"

# ╔═╡ bba7c2d8-0fe6-40f6-9090-ec09df4306ed
stan_bivariate_poisson = "
functions {
 real bivariate_poisson_log_lpmf_(int score1, int score2,
                                  real log_lambda_1, real log_lambda_2, real log_lambda_3) {
    // bivariate Poisson with lambda_3 presenting the correlation
    // e.g. Karlis and Ntzoufras (2003). Analysis of sports data by using bivariate Poisson models
    int m = min(score1, score2);
    vector[m + 1] log_terms;
    for (z in 0 : m) {
      int r1 = score1 - z;
      int r2 = score2 - z;
      log_terms[z + 1] = r1 * log_lambda_1 - lgamma(r1 + 1)
                         + r2 * log_lambda_2 - lgamma(r2 + 1)
                         + z * log_lambda_3 - lgamma(z + 1);
    }
    return -exp(log_lambda_1) - exp(log_lambda_2) - exp(log_lambda_3) + log_sum_exp(log_terms);
}
  real bivariate_poisson_log_lpmf(array[,] int score,
                                  vector log_lambda_1, vector log_lambda_2, real log_lambda_3) {
    // bivariate Poisson lpmf for array[2,N] scores
    array[2] int score_dims = dims(score);
    real total = 0;
    for (i in 1:score_dims[2]) {
      total += bivariate_poisson_log_lpmf_(score[1,i], score[2,i],
                                           log_lambda_1[i], log_lambda_2[i], log_lambda_3);
    }
    return total;
  }
  real bivariate_poisson_log_lpmf(array[] int score,
                                  real log_lambda_1, real log_lambda_2, real log_lambda_3) {
    // bivariate Poisson lpmf for array[2] scores
    return bivariate_poisson_log_lpmf_(score[1], score[2],
                                       log_lambda_1, log_lambda_2, log_lambda_3);
  }
}
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  array[N_games] int score_1;
  array[N_games] int score_2;
}
parameters {
  vector[N_teams] z_o;
  vector[N_teams] z_d;
  real a;
  real b_o;
  real b_d;
  real c;
  real<lower=0> sigma_o;
  real<lower=0> sigma_d;
}
transformed parameters {
  vector[N_teams] o = b_o * prior_score + sigma_o * z_o;
  vector[N_teams] d = b_d * prior_score + sigma_d * z_d;
}
model {
  z_o ~ normal(0, 1);
  z_d ~ normal(0, 1);
  b_o ~ normal(0, 1);
  b_d ~ normal(0, 1);
  a ~ normal(0, 1);
  // prior centered on 1991–1992 Italian serie A data estimate as reported by
  // Karlis and Ntzoufras (2003) and very wide prior around.
  c ~ normal(-1.5, 20);
  sigma_o ~ normal(0, 1);
  sigma_d ~ normal(0, 1);
  {score_1, score_2} ~ bivariate_poisson_log(a + o[team_1] + d[team_2],
                                             a + o[team_2] + d[team_1],
					     c);
}
generated quantities {
  array[N_games] int y_rep;
  array[N_games] int score_1_rep;
  array[N_games] int score_2_rep;
  vector[N_games] log_lik;
  vector[N_games] log_lik2;
  for (n in 1:N_games) {
    int score_c = poisson_log_rng(c);
    score_1_rep[n] = poisson_log_rng(a + o[team_1[n]] + d[team_2[n]]) + score_c;
    score_2_rep[n] = poisson_log_rng(a + o[team_2[n]] + d[team_1[n]]) + score_c;
    y_rep[n] = score_1_rep[n] - score_2_rep[n];
    // log probability using the bivariate Poisson lpmf
    log_lik2[n] = bivariate_poisson_log_lpmf({score_1[n], score_2[n]} |
                                        a + o[team_1[n]] + d[team_2[n]],
                                        a + o[team_2[n]] + d[team_1[n]],
					c);
    // log probability using the Poisson difference lpmf
    // note that lambda3 cancels out in the difference
    int dif = score_1[n] - score_2[n];
    real l1 = exp(o[team_1[n]] + d[team_2[n]]);
    real l2 = exp(o[team_2[n]] + d[team_1[n]]);
    log_lik[n] = -(l1 + l2) + (log(l1) - log(l2))*(dif/2.0) +
                 log(modified_bessel_first_kind(dif, 2.0*sqrt(l1*l2)));
  }
}
";

# ╔═╡ 354297eb-d806-403a-841e-d99f5b04f423
stan_poisson_difference = "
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
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  for (n in 1:N_games) {
    // log probability using the Poisson difference lpmf
    // e.g. Karlis and Ntzoufras (2003). Analysis of sports data by using bivariate Poisson models
    real l1 = exp(a[team_1[n]] - a[team_2[n]]);
    real l2 = exp(a[team_2[n]] - a[team_1[n]]);
    target += -(l1 + l2) + (log(l1) - log(l2))*(dif[n]/2.0) +
      log(modified_bessel_first_kind(to_int(dif[n]), 2.0*sqrt(l1*l2)));
  }
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    int score_1_rep = poisson_log_rng(a[team_1[n]] - a[team_2[n]]);
    int score_2_rep = poisson_log_rng(a[team_2[n]] - a[team_1[n]]);
    y_rep[n] = score_1_rep - score_2_rep;
    // log probability using the Poisson difference lpmf
    // e.g. Karlis and Ntzoufras (2003). Analysis of sports data by using bivariate Poisson models
    real l1 = exp(a[team_1[n]] - a[team_2[n]]);
    real l2 = exp(a[team_2[n]] - a[team_1[n]]);
    log_lik[n] = -(l1 + l2) + (log(l1) - log(l2))*(dif[n]/2.0) +
      log(modified_bessel_first_kind(to_int(dif[n]), 2.0*sqrt(l1*l2)));
  }
}
";

# ╔═╡ 13765fcd-dac4-42ae-aaac-4b1e2d1f8ad1
begin
	fit_bipois = fitwc("bivariate_poisson", stan_bivariate_poisson; delta = 0.95)
	fit_poisdif = fitwc("poisson_difference", stan_poisson_difference)
	(bivariate_poisson = wc_summary(fit_bipois, ["a", "c", "b_o", "b_d", "sigma_o", "sigma_d"]),
	 lambda_3 = mean(exp.(posterior_df(fit_bipois).c)),
	 comparison = loo_compare(["Discrete" => loos["discr"][2], "Bivariate Poisson" => loo_of(fit_bipois)[2], "Poisson difference" => loo_of(fit_poisdif)[2]]))
end

# ╔═╡ 10d9ca3e-c126-48bb-915d-e0a67e896bfb
md"
As in the book, no clear difference in predictive performance compared to the discretized normal model (here the Poisson difference model is about 2 better, with se 1.6); the dependence ``\lambda_3 \approx 0.1`` between the scores is small.
"

# ╔═╡ Cell order:
# ╠═ee63c5bf-d2db-4862-a948-ecc1b139d45f
# ╠═46498a81-a175-4fec-9066-81a78a308118
# ╠═d7cc8133-a7ec-4c15-b56d-e7b733ec8a13
# ╟─912fb857-88f6-4286-9aba-b4e7a025fa7f
# ╟─1764a7c6-518b-4edb-90c8-9aeb18530c0a
# ╠═c9e499cf-b4de-4cfe-9603-c5d3519ded47
# ╟─dac393cc-e86f-4478-bfb8-5647bca6517d
# ╠═b9ecd275-1e64-45a8-b41a-a9d0a58c4d05
# ╠═36935cf7-08ca-4db2-90a6-fe31eda3983f
# ╠═0e28829a-8232-44ae-a5e1-670a8bf66dd5
# ╟─5437896f-85af-416b-9af2-9bbc45ad6865
# ╠═df2b2034-ff14-4a52-8c57-2deba4a28217
# ╠═d3cd81f1-994c-410e-ac3f-12ee8b5c9790
# ╠═89c740f2-1661-4087-96eb-ff5ecd52da1b
# ╟─9a3aa791-8bb3-4333-ac0c-fdf5faf6e3f3
# ╠═b253b1ab-050b-4b7e-bb28-dd8c269dcc55
# ╠═7f507d57-09da-4f15-81d1-f84fe067477b
# ╠═aae5560c-2574-48d5-bf75-a703a6efc1c9
# ╠═faef670d-c28e-4ac0-87ea-b1b9fed7f647
# ╟─2238d0a5-26d5-41d9-99d7-5a68c489fe17
# ╠═56e49c25-fb2a-43f3-a501-1f413d405a7a
# ╟─541b9ca1-8fa8-415c-b00f-d9526cfc888d
# ╠═53c5d850-6bc2-4b85-aa95-b45e57635520
# ╟─ca756d53-f40a-4374-9a0b-27238f46387f
# ╠═d99918af-edb7-4eeb-8189-ac92068c50b7
# ╟─93f94942-7863-4c54-8041-da5b917e90bd
# ╠═9ed40258-b15c-44cf-88ed-c2e99cec47ed
# ╟─59e1d3c6-2cd7-49d3-8566-7f54bb9a79b2
# ╠═b7ded9d6-52ff-48c4-b19a-e60dd8844521
# ╠═235df21d-f284-4f99-801a-1b7e00119f63
# ╠═c8db0eeb-4055-4204-b0fe-3fde6b7bb01b
# ╠═2cbe3fa3-1dac-4e2a-a7f8-70c43fbdb9c6
# ╟─77ecc30d-79ee-45b0-ae1b-49a9cc35b858
# ╠═bba7c2d8-0fe6-40f6-9090-ec09df4306ed
# ╠═354297eb-d806-403a-841e-d99f5b04f423
# ╠═13765fcd-dac4-42ae-aaac-4b1e2d1f8ad1
# ╟─10d9ca3e-c126-48bb-915d-e0a67e896bfb
