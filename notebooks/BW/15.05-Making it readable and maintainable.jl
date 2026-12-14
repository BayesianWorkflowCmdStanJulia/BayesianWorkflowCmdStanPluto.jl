### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 1dc3c295-71b6-47cb-8c3f-168e0375aaf6
using Pkg

# ╔═╡ 192d414c-53d0-4de6-8e06-34f574f7e7bf
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 4468dc60-c860-476a-8c4a-03cec09431a1
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 14a8fc04-5c31-41bd-a3b4-5dbdaeae765f
md" ## Chapter 15.5 - Statistical modeling as software development: making it readable and maintainable."

# ╔═╡ b45cacf5-d2ba-450e-9fa6-dcc16afc4b7b
md" ##### Set page layout for notebook."

# ╔═╡ 449e7279-7c21-46a2-ba23-494dcada4177
notebook_layout()

# ╔═╡ 09d79bd8-5b99-4966-be0b-5dcda90851e7
md"""
The Stan examples of Section 15.5: declarations that document themselves, and `normal_lpdf` instead of a hand-written log density (checking that the two give the same posterior), and sharing code between a series of models through a Stan `functions` block assembled in Julia, so that a fix is made in one place.
"""

# ╔═╡ fb7bf6d8-9019-4206-a8fb-fd7e25233ae3
md" ### Self-documenting declarations and library functions."

# ╔═╡ b4dcddfb-ec36-4d7c-a76c-27d1804ff3ba
stan_opaque = "
data {
  int N;
  vector[N] y;
}
parameters {
  real x17; // oxygen level, should be positive
  real s;
}
model {
  x17 ~ normal(10, 5);
  s ~ exponential(1);
  for (n in 1:N) {
    target += -0.5 * (y[n] - x17)^2 / s^2 - log(s); // y distributed normal(x17, s)
  }
}
";

# ╔═╡ 531d5cd0-e4c7-4446-b9c0-f42043d982db
stan_readable = "
data {
  int<lower=0> N;
  vector[N] oxygen_measurement;
}
parameters {
  real<lower=0> oxygen_level;
  real<lower=0> measurement_sd;
}
model {
  oxygen_level ~ normal(10, 5);
  measurement_sd ~ exponential(1);
  oxygen_measurement ~ normal(oxygen_level, measurement_sd);
}
";

# ╔═╡ 7a56bc28-c83d-44bf-b62a-0b8a2d948a46
md"
The opaque version does not declare that ``x_{17}`` and ``s`` are positive, so the comment is all that says so; a negative ``s`` gives the same density as a positive one (``s^2``) but ``\log(s)`` is undefined. Stan's pedantic mode notices some of this:
"

# ╔═╡ b0c20ef4-03b3-4829-8ef7-3c4eee508993
Base.Text(stanc_warnings(stan_opaque))

# ╔═╡ 5f5a560d-191e-4595-9cc7-0b5c3ee0358e
Base.Text(stanc_warnings(stan_readable))

# ╔═╡ 9b2a7c96-f86a-4730-87c3-0a1171f8df84
md"
With data where the oxygen level is clearly positive, both give the same posterior, but the opaque version needs luck with the sign of ``s`` (and rejects proposals with ``s < 0``):
"

# ╔═╡ 49445e53-9b80-4c96-9ac9-9b8550f20d9a
begin
	y_ox = 8 .+ 1.5 .* randn(Xoshiro(151), 25)
	fit_op = stan(StanModel("opaque_15", stan_opaque), Sample(); data = (N = 25, y = y_ox), seed = 1, init = 1.0)
	fit_rd = stan(StanModel("readable_15", stan_readable), Sample(); data = (N = 25, oxygen_measurement = y_ox), seed = 1)
	po, pr = posterior_df(fit_op), posterior_df(fit_rd)
	DataFrame(version = ["opaque", "readable"],
		mean_level = [mean(po.x17), mean(pr.oxygen_level)], sd_level = [std(po.x17), std(pr.oxygen_level)],
		mean_sd = [mean(po.s), mean(pr.measurement_sd)], ess_bulk_level = [ess_bulk(draws_matrix(fit_op, "x17")), ess_bulk(draws_matrix(fit_rd, "oxygen_level"))])
end

# ╔═╡ 33a78196-e7c1-4291-af58-4c530bd2fd28
md"
Here the chains stayed at positive ``s`` (the initial values were positive and the density goes to zero at ``s = 0``), so the results agree. With initial values drawn from (-2, 2), some chains would start at negative ``s`` and mirror the positive solution.
"

# ╔═╡ 16bfcaf1-15e3-4b3b-a1c0-8fbc8d6c59ec
md" ### Sharing code between models."

# ╔═╡ 7ed9fc6f-6394-4113-8663-f93d39fd2e16
md"
A series of logistic regressions that share a link function and prior. The shared pieces are written once, as a Stan `functions` block in a Julia string, and spliced into each model. Here the link includes the guessing floor of the exam model of Chapter 4: if it has to change (say to a floor of 0.2 for five answer options), it changes in one place.
"

# ╔═╡ 4a20eef4-a845-424f-955d-a7d2eb047b71
shared_functions(; floor = 0.25) = """
functions {
  // probability of a correct answer: guessing floor plus logistic ability
  vector p_correct(vector eta) {
    return $floor + (1 - $floor) * inv_logit(eta);
  }
  real coef_prior_lpdf(vector beta) {
    return normal_lpdf(beta | 0, 2.5);
  }
}
""";

# ╔═╡ 575237f9-f230-4eb2-ac35-1b3643c834d9
begin
	model_body_1 = """
data {
  int<lower=0> N;
  vector[N] x;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  vector[2] beta;
}
model {
  beta ~ coef_prior();
  y ~ bernoulli(p_correct(beta[1] + beta[2] * x));
}
"""
	model_body_2 = """
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] z;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  vector[3] beta;
}
model {
  beta ~ coef_prior();
  y ~ bernoulli(p_correct(beta[1] + beta[2] * x + beta[3] * z));
}
"""
	stan_shared_1 = shared_functions() * model_body_1
	stan_shared_2 = shared_functions() * model_body_2
	Base.Text(stan_shared_1)
end

# ╔═╡ 60b4b719-321a-46c3-8724-9504f2cae834
begin
	rng_s = Xoshiro(152)
	x_s, z_s = randn(rng_s, 300), randn(rng_s, 300)
	y_s = Int.(rand(rng_s, 300) .< 0.25 .+ 0.75 .* logistic.(0.3 .+ 1.2 .* x_s .- 0.5 .* z_s))
	fit_s1 = stan(StanModel("shared_1", stan_shared_1), Sample(); data = (N = 300, x = x_s, y = y_s), seed = 2)
	fit_s2 = stan(StanModel("shared_2", stan_shared_2), Sample(); data = (N = 300, x = x_s, z = z_s, y = y_s), seed = 2)
	p1, p2 = posterior_df(fit_s1), posterior_df(fit_s2)
	DataFrame(coefficient = ["beta.1", "beta.2", "beta.3"], truth = [0.3, 1.2, -0.5],
		model_1_mean = [mean(p1[:, "beta.1"]), mean(p1[:, "beta.2"]), missing],
		model_2_mean = [mean(p2[:, "beta.$i"]) for i in 1:3],
		model_2_rhat = [rhat(draws_matrix(fit_s2, "beta.$i")) for i in 1:3])
end

# ╔═╡ e4c580bf-2c36-4191-8fd4-1be614efdb78
md"
The data were simulated with coefficients (0.3, 1.2, -0.5). Both models estimate the coefficient of ``x`` at about 1.0 and the second puts ``z`` at about -0.3: with 300 binary answers and a guessing floor, the coefficients are only roughly determined, and leaving out ``z`` changes little here. The support package of this project is the same idea on the Julia side: functions used in many notebooks are written and tested once.
"

# ╔═╡ Cell order:
# ╠═1dc3c295-71b6-47cb-8c3f-168e0375aaf6
# ╠═192d414c-53d0-4de6-8e06-34f574f7e7bf
# ╠═4468dc60-c860-476a-8c4a-03cec09431a1
# ╟─14a8fc04-5c31-41bd-a3b4-5dbdaeae765f
# ╟─b45cacf5-d2ba-450e-9fa6-dcc16afc4b7b
# ╠═449e7279-7c21-46a2-ba23-494dcada4177
# ╟─09d79bd8-5b99-4966-be0b-5dcda90851e7
# ╟─fb7bf6d8-9019-4206-a8fb-fd7e25233ae3
# ╠═b4dcddfb-ec36-4d7c-a76c-27d1804ff3ba
# ╠═531d5cd0-e4c7-4446-b9c0-f42043d982db
# ╟─7a56bc28-c83d-44bf-b62a-0b8a2d948a46
# ╠═b0c20ef4-03b3-4829-8ef7-3c4eee508993
# ╠═5f5a560d-191e-4595-9cc7-0b5c3ee0358e
# ╟─9b2a7c96-f86a-4730-87c3-0a1171f8df84
# ╠═49445e53-9b80-4c96-9ac9-9b8550f20d9a
# ╟─33a78196-e7c1-4291-af58-4c530bd2fd28
# ╟─16bfcaf1-15e3-4b3b-a1c0-8fbc8d6c59ec
# ╟─7ed9fc6f-6394-4113-8663-f93d39fd2e16
# ╠═4a20eef4-a845-424f-955d-a7d2eb047b71
# ╠═575237f9-f230-4eb2-ac35-1b3643c834d9
# ╠═60b4b719-321a-46c3-8724-9504f2cae834
# ╟─e4c580bf-2c36-4191-8fd4-1be614efdb78
