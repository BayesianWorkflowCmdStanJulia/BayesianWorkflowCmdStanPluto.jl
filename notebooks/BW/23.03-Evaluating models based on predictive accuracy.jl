### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ a74f51c1-1980-42bf-bb8b-489d4fd359ec
using Pkg

# ╔═╡ c6d650bf-1665-4912-acb9-ff778414cf65
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ c6b20ba1-5d67-4bef-8734-d0d3225f5fb0
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 6d34c06a-c283-4646-b1c7-fefdfb50560b
md" ## Chapter 23.6 - Debugging a model, World Cup football: evaluating models based on predictive accuracy."

# ╔═╡ d55680b9-068e-4fb6-bf92-bf011f6549c1
md" ##### Set page layout for notebook."

# ╔═╡ 8e9307cb-79f0-4676-8fdf-4ca5a9db1be9
notebook_layout()

# ╔═╡ 641d46c8-20a4-437e-a1d9-55390ddd664d
md"""
Section 23.6 of the book: comparing continuous and discrete models with PSIS-LOO, which needs comparable log scores (probabilities, approximated for continuous models by the midpoint rule or by integrating over the rounding interval, with the Jacobian for the square-root models), the interpretable mean predictive probability of the discrete models, and Poisson models.
"""

# ╔═╡ beb62193-3b30-4db3-8f78-bbd310941af5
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

# ╔═╡ 4b910659-971e-4c43-8c7f-c41c44ff02f8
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

# ╔═╡ 3bfcdfa9-c954-4555-aea1-a2740216f93e
begin
	# draws of the chains that finished (a chain that stops early has no "Elapsed" timing in its CSV)
	finished_chains_df(fit) = reduce(vcat, [insertcols!(DataFrame(c.data, c.column_names), 1, :chain => i)
		for (i, c) in enumerate(CmdStan.stan_csvs(fit)) if haskey(c.timing, "Total")])
	loo_of(fit) = psisloo(Matrix((success(fit) ? posterior_df(fit) : finished_chains_df(fit))[:, ["log_lik.$i" for i in 1:64]]))
	fitwc(name, src; kw...) = stan(StanModel("worldcup_" * name, src), Sample(; kw...); data = wc_data, seed = 1)
end;

# ╔═╡ 84b55690-d9db-4fef-9de1-45b3283bae45
md"
### Comparing discrete and continuous models

The discrete model (notebook 23.02), the continuous normal model with `log_lik` the density at the observed differential (midpoint rule), and the continuous model with `log_lik` integrated over the rounding interval:
"

# ╔═╡ d037723e-1175-4ea9-b087-cdd8547bcc55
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

# ╔═╡ afce4aac-a9d4-4dd5-a3f4-2d9e8bbaa701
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

# ╔═╡ 117d67de-30a8-4694-9f4c-1f1fbabdf293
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

# ╔═╡ 96169337-e094-4726-b356-3d3ea9f0c1d6
md"
The square-root models: continuous with the density of the signed square root as `log_lik` (no Jacobian), continuous with `log_lik` integrated over the rounding interval on the original scale including the Jacobian (with `integrate_1d`), and discrete with the same integral in the likelihood:
"

# ╔═╡ 2bd9b7f5-9a4a-4108-b931-9711c58102dd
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

# ╔═╡ 650ea73a-de12-4f53-85bd-51a4c18042a2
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

# ╔═╡ 0a1c04e3-5824-438b-beca-f3d0fd3712f7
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

# ╔═╡ b270e40e-4935-46fd-84fb-1d3af52ccbde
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
	(sqrt_discrete_seconds = round(t_sqrt_discr), sqrt_discrete_cmdstan_success = success(fit_sqrt_discr), sqrt_discrete_finished_chains = unique(finished_chains_df(fit_sqrt_discr).chain), max_k = Dict(n => round(maximum(l[3]); digits = 2) for (n, l) in loos))
end

# ╔═╡ b4600590-9336-460a-9c4c-17639337f2d9
md" Without the Jacobian and the integration over the rounding interval the comparison favors the square-root model:"

# ╔═╡ d451e870-1bfe-4c60-8ffd-06fea31a7a29
loo_compare(["Continuous, normal, sqrt diff, midpoint log_lik, no Jacobian" => loos["sqrt_cont_noj"][2],
	"Continuous, normal, diff, midpoint log_lik" => loos["cont_midp"][2]])

# ╔═╡ 6fa08974-b55f-4d4f-9e6f-6cf776f1f24b
md" The book: ``-31.9`` (se 4.7) for the model on the original scale. With proper `log_lik` computations:"

# ╔═╡ cb4e87d3-0c32-4f88-bfcb-9e9e94af93d7
loo_compare(["Continuous, normal, diff, proper log_lik" => loos["cont"][2],
	"Discrete, latent normal, diff, proper log_lik" => loos["discr"][2],
	"Continuous, normal, sqrt diff, proper log_lik, Jacobian" => loos["sqrt_cont"][2],
	"Discrete, latent normal, sqrt diff, proper log_lik, Jacobian" => loos["sqrt_discr"][2]])

# ╔═╡ 18d40c46-65a1-4e25-8476-c477e3931409
md"
The book: ``-0.5`` (0.5), ``-7.6`` (5.2) and ``-8.4`` (5.2). Taking the square root makes the predictions worse, and the continuous and discrete models do not differ. The midpoint and integrated `log_lik` of the continuous model on the original scale are nearly the same:
"

# ╔═╡ 97551bca-c890-45ef-92df-fb3aea2122dc
loo_compare(["Discrete model" => loos["discr"][2], "Continuous + midpoint log_lik" => loos["cont_midp"][2], "Continuous model" => loos["cont"][2]])

# ╔═╡ baab7d02-4a9e-4615-aebc-a0e46fb694cd
md"
#### LOO-PIT of the discrete model and the continuous square-root model

Randomized PIT values for discrete predictions, ``\Pr(y^{\text{rep}} < y) + U \Pr(y^{\text{rep}} = y)`` with LOO weights, as ECDF differences with a 95% simultaneous band. The square-root model's continuous replications are rounded to integers on the original scale.
"

# ╔═╡ 29c13b7c-49ba-4c69-b320-992e18d03c69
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

# ╔═╡ e8e75e3d-19dd-42d7-b5ae-a6554dc9c77a
md"
### Predictive performance of discrete models

The exponentiated mean pointwise elpd is the geometric mean probability of predicting a left-out score differential exactly. Four discrete models: pooled (no teams, no prior score), hierarchical without prior score, prior score only, and hierarchical with prior score.
"

# ╔═╡ 84a5b4e1-5126-4892-a6f4-390cb42d88bd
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

# ╔═╡ aef94a33-a0c6-479e-96d3-85f48c8cf788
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

# ╔═╡ c0011991-aa21-46f4-8856-2231ef7b86ef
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

# ╔═╡ 20b1d070-1ba6-439b-bc6f-949f96d661a0
begin
	loos_d = ["Hier. w power score" => loos["discr"][2],
		"Power score only" => loo_of(fitwc("discrete_poweronly", stan_discrete_poweronly))[2],
		"Hier. w/o power score" => loo_of(fitwc("discrete_nopower", stan_discrete_nopower))[2],
		"Pooled w/o power score" => loo_of(fitwc("discrete_pooled", stan_discrete_pooled))[2]]
	(mean_probability = DataFrame(model = first.(loos_d), probability = [exp(mean(l)) for l in last.(loos_d)]),
	 comparison = loo_compare(loos_d))
end

# ╔═╡ eda88993-5d14-4510-bbca-e47c6bd83a39
md"
The book: 0.125 for the pooled model, 0.135 hierarchical without prior score, 0.14 with the prior score only, and 0.143 combining both. Some improvement, but much randomness remains in the exact score differential.

### Bivariate Poisson and Poisson difference models

Models for the two scores with attack and defense abilities (bivariate Poisson, with a parameter ``\lambda_3`` for the dependence between the scores, `log_lik` for the score differential) and for the score differential directly (Poisson difference, Skellam):
"

# ╔═╡ 37f47c25-f884-4b43-a7c8-1aece9780e74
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

# ╔═╡ 29de1139-3e9a-4701-bd6d-93b7bb79a554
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

# ╔═╡ fd9aa210-a4af-4195-a9c0-6047c8f88740
begin
	fit_bipois = fitwc("bivariate_poisson", stan_bivariate_poisson; delta = 0.95)
	fit_poisdif = fitwc("poisson_difference", stan_poisson_difference)
	(bivariate_poisson = wc_summary(fit_bipois, ["a", "c", "b_o", "b_d", "sigma_o", "sigma_d"]),
	 lambda_3 = mean(exp.(posterior_df(fit_bipois).c)),
	 comparison = loo_compare(["Discrete" => loos["discr"][2], "Bivariate Poisson" => loo_of(fit_bipois)[2], "Poisson difference" => loo_of(fit_poisdif)[2]]))
end

# ╔═╡ 68aa5950-9a98-49f0-b5c6-e3d916d661cd
md"
As in the book, no clear difference in predictive performance compared to the discretized normal model (here the Poisson difference model is about 2 better, with se 1.6); the dependence ``\lambda_3 \approx 0.1`` between the scores is small.
"

# ╔═╡ Cell order:
# ╠═a74f51c1-1980-42bf-bb8b-489d4fd359ec
# ╠═c6d650bf-1665-4912-acb9-ff778414cf65
# ╠═c6b20ba1-5d67-4bef-8734-d0d3225f5fb0
# ╟─6d34c06a-c283-4646-b1c7-fefdfb50560b
# ╟─d55680b9-068e-4fb6-bf92-bf011f6549c1
# ╠═8e9307cb-79f0-4676-8fdf-4ca5a9db1be9
# ╟─641d46c8-20a4-437e-a1d9-55390ddd664d
# ╠═beb62193-3b30-4db3-8f78-bbd310941af5
# ╠═4b910659-971e-4c43-8c7f-c41c44ff02f8
# ╠═3bfcdfa9-c954-4555-aea1-a2740216f93e
# ╟─84b55690-d9db-4fef-9de1-45b3283bae45
# ╠═d037723e-1175-4ea9-b087-cdd8547bcc55
# ╠═afce4aac-a9d4-4dd5-a3f4-2d9e8bbaa701
# ╠═117d67de-30a8-4694-9f4c-1f1fbabdf293
# ╟─96169337-e094-4726-b356-3d3ea9f0c1d6
# ╠═2bd9b7f5-9a4a-4108-b931-9711c58102dd
# ╠═650ea73a-de12-4f53-85bd-51a4c18042a2
# ╠═0a1c04e3-5824-438b-beca-f3d0fd3712f7
# ╠═b270e40e-4935-46fd-84fb-1d3af52ccbde
# ╟─b4600590-9336-460a-9c4c-17639337f2d9
# ╠═d451e870-1bfe-4c60-8ffd-06fea31a7a29
# ╟─6fa08974-b55f-4d4f-9e6f-6cf776f1f24b
# ╠═cb4e87d3-0c32-4f88-bfcb-9e9e94af93d7
# ╟─18d40c46-65a1-4e25-8476-c477e3931409
# ╠═97551bca-c890-45ef-92df-fb3aea2122dc
# ╟─baab7d02-4a9e-4615-aebc-a0e46fb694cd
# ╠═29c13b7c-49ba-4c69-b320-992e18d03c69
# ╟─e8e75e3d-19dd-42d7-b5ae-a6554dc9c77a
# ╠═84a5b4e1-5126-4892-a6f4-390cb42d88bd
# ╠═aef94a33-a0c6-479e-96d3-85f48c8cf788
# ╠═c0011991-aa21-46f4-8856-2231ef7b86ef
# ╠═20b1d070-1ba6-439b-bc6f-949f96d661a0
# ╟─eda88993-5d14-4510-bbca-e47c6bd83a39
# ╠═37f47c25-f884-4b43-a7c8-1aece9780e74
# ╠═29de1139-3e9a-4701-bd6d-93b7bb79a554
# ╠═fd9aa210-a4af-4195-a9c0-6047c8f88740
# ╟─68aa5950-9a98-49f0-b5c6-e3d916d661cd
