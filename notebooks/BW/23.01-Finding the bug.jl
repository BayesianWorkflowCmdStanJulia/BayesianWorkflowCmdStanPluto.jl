### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ a4dd1fcf-643a-41a2-8afc-a47bbe446f23
using Pkg

# ╔═╡ 3b9921f8-aa43-4808-8d23-2a5906328f22
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ a09bc402-3e39-4f1f-849c-dbe8a3fde874
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 4a3d8b59-5b77-4527-9cea-450cc35fb5ec
md" ## Chapter 23.1-23.3 - Debugging a model, World Cup football: a model for score differentials and finding the bug."

# ╔═╡ 0a459287-81c1-4201-a910-65971c2177f3
md" ##### Set page layout for notebook."

# ╔═╡ f667dcfa-819c-4162-9550-8a267e4b024c
notebook_layout()

# ╔═╡ 332d9f8b-a005-4bb6-81d7-1bae8d8a3bbc
md"""
Sections 23.1-23.3 of the book (`world_cup/world_cup.R` and the Stan programs in `world_cup`): an item-response model for the score differentials of the 64 games of the 2014 football World Cup, with team abilities partially pooled toward the pre-tournament Soccer Power Index. The first program, on the signed square root of the score differentials, has a bug that a posterior predictive check reveals.
"""

# ╔═╡ 700f2cb8-466b-44cc-9462-c9c3cff6e5dc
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

# ╔═╡ 88323719-51db-47b9-b34c-2b4fb1a544fb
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

# ╔═╡ cf550ed1-5417-4d63-8f62-10d5dbd5863d
md"
### The model

For game ``i`` between teams ``j_1[i]`` and ``j_2[i]``, the signed square root of the score differential follows a ``t_7`` distribution,

```math
y_i \sim t_7(a_{j_1[i]} - a_{j_2[i]}, \sigma_y), \qquad a_j = b \cdot \text{prior\_score}_j + \sigma_a \alpha_j, \qquad \alpha_j \sim \text{normal}(0, 1),
```

with the prior scores (the ranking rescaled to mean 0 and sd 1/2) and normal(0, 1) priors on ``b``, ``\sigma_a`` and ``\sigma_y``. The book's program, with its mistake:
"

# ╔═╡ c8ea954e-af13-4221-b144-e7db03ff40e2
stan_first_try = "
/* This program has a mistake in it, as will be explained later */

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
  for (i in 1:N_games) {
    sqrt_dif[i] = (step(dif[i]) - 0.5) * sqrt(abs(dif[i]));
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
";

# ╔═╡ f4b4864a-3be0-4566-b01c-320a20fef9b3
begin
	fit_1 = stan(StanModel("worldcup_first_try", stan_first_try), Sample(); data = wc_data, seed = 1)
	wc_summary(fit_1, ["a[1]", "a[2]", "a[32]", "b", "sigma_a", "sigma_y"])
end

# ╔═╡ 87c0b871-021b-484e-8930-a547f359500e
md"
The book: ``a_1 = 0.29``, ``a_2 = 0.37``, ``a_{32} = -0.39``, ``b = 0.45``, ``\sigma_a = 0.17``, ``\sigma_y = 0.42``. Teams with a higher prior ranking did better (``b > 0``), and ``\sigma_a`` is small: the final abilities are not far from the initial ranking.

#### Figure 23.1: estimated team abilities (square root scale), teams in order of the prior ranking.
"

# ╔═╡ 0845b738-0160-4273-80d5-5b2c5c82b89d
let f = Figure(; size = (600, 700))
	abilities!(Axis(f[1, 1]; title = "Team quality (estimate ± 1 s.e.)"), posterior_df(fit_1))
	f
end

# ╔═╡ e5227b19-eaf9-42a3-a04d-8ed3ae7eeb95
md"
### Model checking

Replications of the games, transformed back from the signed square root scale:
"

# ╔═╡ 1c2479ab-b713-4989-857f-d5e8b5da2a54
stan_with_replication = "
/* This program has a mistake in it, as will be explained later */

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
  for (i in 1:N_games) {
    sqrt_dif[i] = (step(dif[i]) - 0.5)*sqrt(abs(dif[i]));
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
  for (n in 1:N_games) {
    y_rep[n] = student_t_rng(df, a[team_1[n]] - a[team_2[n]], sigma_y);
  }
  y_rep_original_scale = y_rep .* abs(y_rep);
}
";

# ╔═╡ 873a3de3-b30d-47fc-853d-da73fa4f8d01
begin
	fit_1_rep = stan(StanModel("worldcup_with_replication", stan_with_replication), Sample(); data = wc_data, seed = 1)
	post_1_rep = posterior_df(fit_1_rep)
end;

# ╔═╡ 6798ec0c-4ded-4743-8e6c-c2173a3b6593
md" #### Figure 23.2: game score differentials compared to 95% posterior predictive intervals, games in time order."

# ╔═╡ 9bcc328b-3f11-4be9-9b14-dc9f5cb3a6d6
let f = Figure(; size = (650, 1000))
	cov = ppc_games!(Axis(f[1, 1]; title = "Game score differentials compared to 95% predictive interval from model"),
		draws(post_1_rep, "y_rep_original_scale", 64), dif)
	Label(f[2, 1], "coverage of the 95% intervals: $(round(cov; digits = 2))")
	f
end

# ╔═╡ 2d7b6335-ce3a-4d2e-9f15-431d689a4048
md"
Something went wrong: far more than 5% of the games are outside the 95% intervals. Replacing the ``t`` by a normal, or estimating its degrees of freedom, does not help, and discreteness cannot explain intervals this far off. Is it the square root? Model the score differentials directly:
"

# ╔═╡ b09f654f-11c6-4291-9ded-8f69955ec0df
stan_no_sqrt = "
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
  dif ~ student_t(df, a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] y_rep;
  for (n in 1:N_games) {
    y_rep[n] = student_t_rng(df, a[team_1[n]] - a[team_2[n]], sigma_y);
  }
}
";

# ╔═╡ 7876aef1-6b6c-4089-a892-85c4279e6bba
begin
	fit_2 = stan(StanModel("worldcup_no_sqrt", stan_no_sqrt), Sample(); data = wc_data, seed = 1)
	post_2 = posterior_df(fit_2)
	wc_summary(fit_2, ["a[1]", "a[32]", "b", "sigma_a", "sigma_y"])
end

# ╔═╡ 2b123f19-a621-4d40-942c-5e6feede3a9a
md" #### Figures 23.3 and 23.4: team abilities and the posterior predictive check of the model without the square root."

# ╔═╡ 5f42d72a-b310-4a71-aca6-6770a320cd13
let f = Figure(; size = (1200, 1000))
	abilities!(Axis(f[1, 1]; title = "Team quality (estimate ± 1 s.e.)\n(model with no square root)"), post_2)
	cov = ppc_games!(Axis(f[1, 2]; title = "Game score differentials compared to 95% predictive interval\n(model with no square root)"),
		draws(post_2, "y_rep", 64), dif)
	Label(f[2, 2], "coverage of the 95% intervals: $(round(cov; digits = 2))")
	f
end

# ╔═╡ f5c7cbd5-b533-4597-9f01-05e4338a5375
md"
The estimates are similar, on a different scale, and now about 95% of the outcomes are inside the 95% intervals.

### Finding the bug

The signed square root in the transformed data block,

```stan
sqrt_dif[i] = (step(dif[i]) - 0.5) * sqrt(abs(dif[i]));
```

is missing a factor of 2: `step(dif[i]) - 0.5` is ``\pm 0.5``, not ``\pm 1``. The corrected program:
"

# ╔═╡ 1250c557-ed24-46bf-9b3e-68ee24b13643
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

# ╔═╡ defa0c8a-cdd0-4741-aaac-f0659d5d6e0d
begin
	fit_3 = stan(StanModel("worldcup_fixed", stan_fixed), Sample(); data = wc_data, seed = 1)
	post_3 = posterior_df(fit_3)
	wc_summary(fit_3, ["a[1]", "a[32]", "b", "sigma_a", "sigma_y"])
end

# ╔═╡ c8a82d71-0525-4d0a-8843-9778fc8012cf
md" #### Figure 23.5: (a) team abilities and (b) the posterior predictive check of the corrected model."

# ╔═╡ 3a5b9b96-11d3-4af8-b3ed-e0d70aa60820
let f = Figure(; size = (1200, 1000))
	abilities!(Axis(f[1, 1]; title = "Team quality (estimate ± 1 s.e.)\n(corrected model)"), post_3)
	cov = ppc_games!(Axis(f[1, 2]; title = "Game score differentials compared to 95% predictive interval\n(corrected model)"),
		draws(post_3, "y_rep_original_scale", 64), dif)
	Label(f[2, 2], "coverage of the 95% intervals: $(round(cov; digits = 2))")
	f
end

# ╔═╡ b9c0cd54-760b-4ad7-a6ad-1a81fd6d76e8
md"
All is fine now. The routine comparison of data with the posterior predictive distribution found the mistake. The final 95% predictive intervals are wide: with this information we cannot say much about any individual game.
"

# ╔═╡ Cell order:
# ╠═a4dd1fcf-643a-41a2-8afc-a47bbe446f23
# ╠═3b9921f8-aa43-4808-8d23-2a5906328f22
# ╠═a09bc402-3e39-4f1f-849c-dbe8a3fde874
# ╟─4a3d8b59-5b77-4527-9cea-450cc35fb5ec
# ╟─0a459287-81c1-4201-a910-65971c2177f3
# ╠═f667dcfa-819c-4162-9550-8a267e4b024c
# ╟─332d9f8b-a005-4bb6-81d7-1bae8d8a3bbc
# ╠═700f2cb8-466b-44cc-9462-c9c3cff6e5dc
# ╠═88323719-51db-47b9-b34c-2b4fb1a544fb
# ╟─cf550ed1-5417-4d63-8f62-10d5dbd5863d
# ╠═c8ea954e-af13-4221-b144-e7db03ff40e2
# ╠═f4b4864a-3be0-4566-b01c-320a20fef9b3
# ╟─87c0b871-021b-484e-8930-a547f359500e
# ╠═0845b738-0160-4273-80d5-5b2c5c82b89d
# ╟─e5227b19-eaf9-42a3-a04d-8ed3ae7eeb95
# ╠═1c2479ab-b713-4989-857f-d5e8b5da2a54
# ╠═873a3de3-b30d-47fc-853d-da73fa4f8d01
# ╟─6798ec0c-4ded-4743-8e6c-c2173a3b6593
# ╠═9bcc328b-3f11-4be9-9b14-dc9f5cb3a6d6
# ╟─2d7b6335-ce3a-4d2e-9f15-431d689a4048
# ╠═b09f654f-11c6-4291-9ded-8f69955ec0df
# ╠═7876aef1-6b6c-4089-a892-85c4279e6bba
# ╟─2b123f19-a621-4d40-942c-5e6feede3a9a
# ╠═5f42d72a-b310-4a71-aca6-6770a320cd13
# ╟─f5c7cbd5-b533-4597-9f01-05e4338a5375
# ╠═1250c557-ed24-46bf-9b3e-68ee24b13643
# ╠═defa0c8a-cdd0-4741-aaac-f0659d5d6e0d
# ╟─c8a82d71-0525-4d0a-8843-9778fc8012cf
# ╠═3a5b9b96-11d3-4af8-b3ed-e0d70aa60820
# ╟─b9c0cd54-760b-4ad7-a6ad-1a81fd6d76e8
