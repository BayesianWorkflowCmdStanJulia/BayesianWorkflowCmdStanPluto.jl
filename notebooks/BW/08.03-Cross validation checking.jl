### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ f9f18b77-2ad9-409e-9d9e-7f7643f51ce2
using Pkg

# ╔═╡ cd30be14-27ed-41b2-89a4-bd13d17a3ead
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ f773ec53-8420-4f64-b46e-1452a20aa04d
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 0bf78a81-5d05-470e-89ac-db80f80169e9
md" ## Chapter 8.3 - Visualizing and checking fitted models: cross validation checking."

# ╔═╡ ffe9e526-9e9f-446f-846e-e9740fce226a
md" ##### Set page layout for notebook."

# ╔═╡ 26b23af1-50b0-4f68-908d-ab320006548c
notebook_layout()

# ╔═╡ 1be7aaf3-c281-4ef6-a8a6-3a34be57c603
md"""
Section 8.3 of the book: posterior PIT compared with leave-one-out PIT for a flexible hierarchical model (Figure 8.9). The book uses the Nabiximols data of Chapter 18; here data of the same shape are simulated: 1-4 counts out of 28 days for each of 128 people.
"""

# ╔═╡ eeaa24cb-dddd-4bd8-aaf3-ede8ad02014e
begin
	rng = Xoshiro(2026)
	n_people = 128
	n_obs = rand(rng, 1:4, n_people)
	person = reduce(vcat, [fill(i, n_obs[i]) for i in 1:n_people])
	a_true = 1.5 .* randn(rng, n_people)
	m_true = logistic.(0.5 .+ a_true[person])
	y_days = [rand(rng, Binomial(28, rand(rng, Beta(m * 3, (1 - m) * 3)))) for m in m_true]
	(observations = length(y_days), people = n_people, zeros = count(==(0), y_days), all_28 = count(==(28), y_days))
end

# ╔═╡ df518d70-1503-4e98-b12f-673f4e564470
md"
Two models with a varying intercept for each person: a binomial model, which ignores the overdispersion within a person, and a beta-binomial model, which is the model used to simulate the data.
"

# ╔═╡ 93335698-65b7-471b-a7d9-2750455c6f19
stan_days = "
data {
  int<lower=0> N, J;
  array[N] int<lower=1, upper=J> person;
  array[N] int<lower=0> y;
  int<lower=1> trials;
  int<lower=0, upper=1> beta_binomial;
}
parameters {
  real mu;
  real<lower=0> sigma_a;
  vector[J] z;
  array[beta_binomial] real<lower=0> phi;
}
transformed parameters {
  vector[N] m = inv_logit(mu + sigma_a * z[person]);
}
model {
  mu ~ normal(0, 2);
  sigma_a ~ normal(0, 2);
  z ~ std_normal();
  phi ~ exponential(0.1);
  if (beta_binomial)
    y ~ beta_binomial(trials, m * phi[1], (1 - m) * phi[1]);
  else
    y ~ binomial(trials, m);
}
generated quantities {
  array[N] int y_rep;
  vector[N] log_lik;
  for (i in 1:N) {
    if (beta_binomial) {
      y_rep[i] = beta_binomial_rng(trials, m[i] * phi[1], (1 - m[i]) * phi[1]);
      log_lik[i] = beta_binomial_lpmf(y[i] | trials, m[i] * phi[1], (1 - m[i]) * phi[1]);
    } else {
      y_rep[i] = binomial_rng(trials, m[i]);
      log_lik[i] = binomial_lpmf(y[i] | trials, m[i]);
    }
  }
}
";

# ╔═╡ 5c35baeb-662e-410f-9bc4-b2e31da734d8
md"
For counts, the PIT is randomized: ``\Pr(y^{\rm rep} < y) + u \Pr(y^{\rm rep} = y)`` with ``u`` uniform, so that it is uniform for a calibrated model. For the posterior PIT every draw has weight ``1/S``; for LOO-PIT the draws get the Pareto-smoothed importance weights of `psis_weights`.
"

# ╔═╡ d4133705-6bae-4372-9b30-6c2b822ecde5
function randomized_pit(yrep, y, w, u)
	[sum(view(w, :, i) .* (view(yrep, :, i) .< y[i])) + u[i] * sum(view(w, :, i) .* (view(yrep, :, i) .== y[i]))
		for i in eachindex(y)]
end;

# ╔═╡ 705433ed-607c-42ea-849e-b858c0751ac6
begin
	m_days = StanModel("days", stan_days)
	u_pit = rand(Xoshiro(5), length(y_days))
	checks = map([(0, "binomial"), (1, "beta-binomial")]) do (bb, label)
		post = posterior_df(stan(m_days, Sample(; delta = 0.9); seed = 1,
			data = (N = length(y_days), J = n_people, person, y = y_days, trials = 28, beta_binomial = bb)))
		yrep = Matrix(select(post, r"^y_rep\."))
		ll = Matrix(select(post, r"^log_lik\."))
		w_loo, ks = psis_weights(ll)
		(label = label, pit = randomized_pit(yrep, y_days, fill(1 / size(ll, 1), size(ll)), u_pit),
		 loo_pit = randomized_pit(yrep, y_days, w_loo, u_pit), elpd_loo = psisloo(ll)[1], pareto_k = pk_qualify(ks))
	end
	DataFrame([(model = c.label, elpd_loo = c.elpd_loo, pareto_k = c.pareto_k) for c in checks])
end

# ╔═╡ ce07fba2-b9a3-4d04-bc9b-3029184d256c
function pit_ecdf!(ax, pit; difference = false, prob = 0.95)
	z, lo, hi = pit_ecdf_band(length(pit); prob)
	F = [mean(pit .<= zi) for zi in z]
	off = difference ? z : zero(z)
	band!(ax, z, lo .- off, hi .- off; color = (:grey, 0.3))
	difference ? hlines!(ax, [0]; color = :black, linestyle = :dash) :
		lines!(ax, [0, 1], [0, 1]; color = :black, linestyle = :dash)
	lines!(ax, z, F .- off; color = all(lo .<= F .<= hi) ? :blue : :red, linewidth = 2)
	all(lo .<= F .<= hi)
end;

# ╔═╡ ba2af2b2-5b34-41f9-af36-a3014e93da37
let
	f = Figure(; size = (1000, 750))
	for (i, c) in enumerate(checks), (j, (pit, label)) in enumerate([(c.pit, "posterior PIT"), (c.loo_pit, "LOO-PIT")])
		ax = Axis(f[i, j]; title = "$(c.label) model: $label", xlabel = label, ylabel = "ECDF difference")
		pit_ecdf!(ax, pit; difference = true)
	end
	f
end

# ╔═╡ 32de9694-aaa4-4f46-a624-7ec65ca5ca23
md"
For the beta-binomial model, the posterior PIT values pile up around 0.5 (the ECDF difference goes below zero before 0.5 and above after it, an S shape): with a parameter per person and only 1-4 counts each, the fit is pulled toward each observation. LOO-PIT removes this artifact. For the binomial model, which is too narrow, LOO-PIT shows the opposite problem, too many PIT values near 0 and 1, more clearly than the posterior PIT, where the double use of the data partly hides it. The Pareto k values tell how far the importance-sampling approximation can be trusted; with a parameter per person some k values are high (many for the binomial model, whose misfit makes single observations influential), and exact leave-one-out refits for those observations would be the next step.
"

# ╔═╡ Cell order:
# ╠═f9f18b77-2ad9-409e-9d9e-7f7643f51ce2
# ╠═cd30be14-27ed-41b2-89a4-bd13d17a3ead
# ╠═f773ec53-8420-4f64-b46e-1452a20aa04d
# ╟─0bf78a81-5d05-470e-89ac-db80f80169e9
# ╟─ffe9e526-9e9f-446f-846e-e9740fce226a
# ╠═26b23af1-50b0-4f68-908d-ab320006548c
# ╟─1be7aaf3-c281-4ef6-a8a6-3a34be57c603
# ╠═eeaa24cb-dddd-4bd8-aaf3-ede8ad02014e
# ╟─df518d70-1503-4e98-b12f-673f4e564470
# ╠═93335698-65b7-471b-a7d9-2750455c6f19
# ╟─5c35baeb-662e-410f-9bc4-b2e31da734d8
# ╠═d4133705-6bae-4372-9b30-6c2b822ecde5
# ╠═705433ed-607c-42ea-849e-b858c0751ac6
# ╠═ce07fba2-b9a3-4d04-bc9b-3029184d256c
# ╠═ba2af2b2-5b34-41f9-af36-a3014e93da37
# ╟─32de9694-aaa4-4f46-a624-7ec65ca5ca23
