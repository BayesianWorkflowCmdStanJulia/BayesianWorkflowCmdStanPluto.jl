### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 2420513b-ed7a-445b-8c25-1d19ef3dcae9
using Pkg

# ╔═╡ e4c46d3f-bf44-4ae1-9db6-3a924a6b43d3
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 637db62f-18aa-4a1b-aaf9-46317a72ee35
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 6d5162e0-9d80-4f5d-849d-da24e480e161
md" ## Chapter 12.6 - Diagnosing and fixing problems with fitting: exercises 12.1 and 12.4-12.7."

# ╔═╡ 5c7fc4ed-25a9-4f78-bbd4-03a503e695ff
md" ##### Set page layout for notebook."

# ╔═╡ 0bd16e12-59f7-407f-9d0e-5d1bddfe6d04
notebook_layout()

# ╔═╡ 0731d802-88d5-4583-9209-06bf04ec1b0d
md"""
Worked versions of exercises 12.1 (logistic regressions where HMC fails), 12.4 (a reciprocal regression), 12.5 and 12.6 (checking Monte Carlo standard errors against an exact posterior) and 12.7 (a measurement error model). Exercises 12.2, 12.3 and 12.8-12.10 are in the next notebook.
"""

# ╔═╡ 0314e58c-f401-45e2-a291-32e46505430d
# Convergence summary of a fit for some variables: R-hat, bulk and tail ESS, and the
# numbers of divergent transitions and of transitions that hit the maximum tree depth.
function diagnostics(fit, vars)
	sd = sampler_diagnostics(fit)
	DataFrame(map(vars) do v
		x = draws_matrix(fit, v)
		(variable = v, mean = mean(x), sd = std(vec(x)), q5 = quantile(vec(x), 0.05), q95 = quantile(vec(x), 0.95),
		 rhat = rhat(x), ess_bulk = ess_bulk(x), ess_tail = ess_tail(x),
		 divergent = sum(sd.divergent), treedepth_hits = sum(sd.treedepth_hits))
	end)
end;

# ╔═╡ b3e43d11-99b3-4b32-bf04-844049b0ae9c
md" ### Exercise 12.1: logistic regression with ``x_i = i``."

# ╔═╡ b58f977f-546a-4138-8b25-dd8dc298391e
stan_logit_x = "
data {
  int<lower=0> N;
  vector[N] x;
  array[N] int<lower=0, upper=1> y;
  int<lower=0, upper=2> prior;   // 0: flat, 1: normal(0, 100) on b, 2: cauchy(0, 0.001) on b
}
parameters {
  real a;
  real b;
}
model {
  if (prior == 1) b ~ normal(0, 100);
  if (prior == 2) b ~ cauchy(0, 0.001);
  y ~ bernoulli_logit(a + b * x);
}
";

# ╔═╡ 4c208ae8-93be-47a7-9803-88baee7bc899
begin
	m_logit_x = StanModel("logit_x", stan_logit_x)
	x100 = collect(1.0:100)
	y_sep = Int.(x100 .> 50)
	y_alt = [isodd(i) ? 0 : 1 for i in 1:100]
	fit_121a = stan(m_logit_x, Sample(); data = (N = 100, x = x100, y = y_sep, prior = 0), seed = 12)
	fit_121b = stan(m_logit_x, Sample(); data = (N = 100, x = x100, y = y_alt, prior = 2), seed = 12)
	fit_121c = stan(m_logit_x, Sample(); data = (N = 100, x = x100, y = y_alt, prior = 0), seed = 12)
	vcat(insertcols!(diagnostics(fit_121a, ["a", "b"]), 1, :case => "(a) y = x > 50, flat prior"),
		insertcols!(diagnostics(fit_121b, ["a", "b"]), 1, :case => "(b) 0, 1, 0, 1, ..., b ~ cauchy(0, 0.001)"),
		insertcols!(diagnostics(fit_121c, ["a", "b"]), 1, :case => "0, 1, 0, 1, ..., flat prior"))
end

# ╔═╡ b6dd1cc4-6766-4c34-86e9-60fe462c40e5
md"
(a) With complete separation (``y_i = 1`` exactly when ``x_i > 50``) and a flat prior the likelihood keeps increasing as ``b \to \infty`` with ``a = -50.5 b``: the posterior is improper and the chains drift off. (b) The alternating data are fit fine with a flat prior (``b`` near 0). A prior that is a very narrow spike with very heavy tails, such as ``b \sim \text{Cauchy}(0, 0.001)``, has extreme variation in curvature: near zero the step size must be tiny, in the tails it is far too small, and HMC mixes badly.
"

# ╔═╡ 76d01670-561f-4e6b-8a21-a2bbe1b63abe
md" ### Exercise 12.4: ``y_i \sim \text{normal}(1/(a + b x_i), \sigma)``."

# ╔═╡ c19ba9fc-7618-4c2b-ac70-3b040bfc3223
stan_recip = "
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real<lower=0> a;
  real<lower=0> b;
  real<lower=0> sigma;
}
model {
  a ~ normal(0, 1);
  b ~ normal(0, 1);
  y ~ normal(1 ./ (a + b * x), sigma);
}
";

# ╔═╡ 9e1e1bd8-e8ef-4e11-85e0-45323fdb5e6d
begin
	m_recip = StanModel("recip", stan_recip)
	function recip_data(a, b, σ; n = 100, seed = 13)
		rng = Xoshiro(seed)
		x = 10 .* rand(rng, n)
		(N = n, x = x, y = 1 ./ (a .+ b .* x) .+ σ .* randn(rng, n))
	end
	d_recip = recip_data(0.2, 0.3, 0.2)
	fit_recip = stan(m_recip, Sample(); data = d_recip, seed = 13)
	opt_recip = DataFrame(stan(m_recip, Optimize(); data = d_recip, seed = 13))
	diagnostics(fit_recip, ["a", "b", "sigma"])
end

# ╔═╡ 1eab1913-1a9a-48f0-badd-e085344085db
(optimum_a = opt_recip.a[1], optimum_b = opt_recip.b[1], optimum_sigma = opt_recip.sigma[1])

# ╔═╡ 7a90b5da-9161-4e32-9b9b-eb4210b451dd
md" (c) The data with the curves of the posterior mode, the posterior medians, and 20 draws:"

# ╔═╡ 5ae64880-2460-43b5-81ca-d20024aba75f
let
	p = posterior_df(fit_recip)
	xs = range(0, 10; length = 200)
	f = Figure(; size = (800, 400))
	ax = Axis(f[1, 1]; xlabel = "x", ylabel = "y")
	for i in rand(Xoshiro(1), 1:nrow(p), 20)
		lines!(ax, xs, 1 ./ (p.a[i] .+ p.b[i] .* xs); color = (:grey, 0.4))
	end
	scatter!(ax, d_recip.x, d_recip.y; color = :black, markersize = 5)
	lines!(ax, xs, 1 ./ (opt_recip.a[1] .+ opt_recip.b[1] .* xs); color = :red, linewidth = 2, label = "posterior mode")
	lines!(ax, xs, 1 ./ (median(p.a) .+ median(p.b) .* xs); color = :blue, linewidth = 2, linestyle = :dash, label = "posterior medians")
	axislegend(ax)
	f
end

# ╔═╡ 7a7a8dee-18b1-48d9-aa20-49cab895930b
md"
(d) Harder settings: a small ``a`` makes ``1/(a + bx)`` explode near ``x = 0``, so a few points determine ``a`` and the curvature varies strongly; a large noise level relative to the signal leaves ``a`` and ``b`` poorly identified:
"

# ╔═╡ 76a35a4f-c4e3-4c7e-9bd2-f2213653cede
vcat([insertcols!(diagnostics(stan(m_recip, Sample(); data = recip_data(a, b, σ), seed = 13), ["a", "b"]), 1,
	:truth => "a = $a, b = $b, σ = $σ") for (a, b, σ) in [(0.01, 0.3, 0.2), (0.2, 0.3, 2.0), (2.0, 3.0, 0.2)]]...)

# ╔═╡ 4ab48edf-ad3e-492f-925e-529277b3ca38
md"
All three still mix well. With ``a = 0.01`` the points near ``x = 0`` pin ``a`` down precisely; with ``\sigma = 2`` the parameters are uncertain but recovered within their uncertainty. With ``a = 2``, ``b = 3`` the curve ``1/(a + bx)`` is small and flat, the data say little, and the normal(0, 1) priors pull the estimates down (``b`` = 1.9 ± 0.5 against 3): not a computational failure but a prior that conflicts with the truth. With the positivity constraints and proper priors this model is hard to break; the trouble would come with flat priors and ``a + bx`` near 0.
"

# ╔═╡ 9c8520b6-f0f7-484f-a0c8-2d20e8b00d1c
md" ### Exercise 12.5: Monte Carlo error against the computed MCSE."

# ╔═╡ 4685ac51-a024-4963-a216-971aa75fca9c
stan_exact_lm = "
transformed data {
  matrix[3, 2] X = [[1, 1, 1], [1, 2, 3]]';
  vector[3] y = [0, 15, 15]';
}
parameters {
  vector[2] beta;
}
model {
  y ~ normal(X * beta, 1);
}
generated quantities {
  vector[2] beta_hat = inverse(X' * X) * X' * y;
  matrix[2, 2] beta_cov = inverse(X' * X);
}
";

# ╔═╡ 360a7b89-b6b0-456e-832c-d33f7829095a
md" #### The MCSE of the posterior sd, for exercise 12.6."

# ╔═╡ a1f482d8-60cc-4749-b03d-722fe88e6969
md"
For exercise 12.6(b), the MCSE of the posterior sd from a single fit: the variance ``s^2`` is the mean of ``(\theta - \bar{\theta})^2``, whose MCSE follows from its own ESS; by the delta method ``\text{MCSE}(s) \approx \text{MCSE}(s^2)/(2s)`` (as `mcse_sd` in the R package `posterior`):
"

# ╔═╡ 87fa6cae-1e0d-41e9-b3fd-6091bf8d1f7a
function mcse_sd(x)
	x = draws_matrix(x)
	s2 = (x .- mean(x)) .^ 2
	sqrt(var(vec(s2)) / ess_mean(s2)) / (2 * std(vec(x)))
end;

# ╔═╡ 92b0256e-5c94-4f6c-9b5f-27f66d015eff
begin
	m_exact = StanModel("exact_lm", stan_exact_lm)
	exact = map(1:100) do seed
		fit = stan(m_exact, Sample(); seed = 1000 + seed)
		b1, b2 = draws_matrix(fit, "beta.1"), draws_matrix(fit, "beta.2")
		(err1 = mean(b1) + 5, err2 = mean(b2) - 7.5, mcse1 = mcse_mean(b1), mcse2 = mcse_mean(b2),
		 sd1 = std(vec(b1)), mcse_sd1 = mcse_sd(b1))
	end |> DataFrame
end;

# ╔═╡ bacde123-016a-48f7-813e-3ca7f2aa47f8
md"
Over 100 runs, the actual errors of the posterior means compared to the average computed MCSE:
"

# ╔═╡ 6121fd49-5919-4bb2-b10e-305c719e9f78
(sd_error_beta1 = std(exact.err1), mean_mcse_beta1 = mean(exact.mcse1),
 sd_error_beta2 = std(exact.err2), mean_mcse_beta2 = mean(exact.mcse2),
 share_within_2_mcse = mean(abs.(exact.err1) .< 2 .* exact.mcse1))

# ╔═╡ 59453b1c-938c-4764-8f67-1bb8fb98ca8b
md"
The computed MCSE agrees with the actual Monte Carlo error: 98 of the 100 errors are within two MCSE.
"

# ╔═╡ 5f634340-3ccb-4a36-aad0-b437aeedbb9c
md" ### Exercise 12.6: the MCSE of the posterior sd."

# ╔═╡ 32a3d04b-1b33-4c37-8a79-2a860f9c5cc5
(brute_force_mcse_sd = std(exact.sd1), mean_computed_mcse_sd = mean(exact.mcse_sd1), mean_sd = mean(exact.sd1), exact_sd = sqrt(7 / 3))

# ╔═╡ 74f1b59c-82a0-4968-9c9a-58126fa8a47f
md"
(a) The brute-force MCSE of ``\text{sd}(\beta_1|y)``, the sd of the 100 repeated estimates (0.033), is close to (b) the average single-fit estimate from `mcse_sd` defined above (0.038).
"

# ╔═╡ 004cfaa1-68de-419a-9059-3e5b195d7157
md" ### Exercise 12.7: measurement error in a predictor."

# ╔═╡ 5e97fd19-9bb4-4ba7-a671-05e6cbebb10c
stan_meas_err = "
data {
  int<lower=0> N;
  vector[N] x_star;
  vector[N] y;
  real<lower=0> sigma_x_star;
}
parameters {
  real a;
  real b;
  real<lower=0> sigma_y;
  real mu_x;
  real<lower=0> sigma_x;
  vector[N] x;
}
model {
  a ~ normal(0, 5);
  b ~ normal(0, 5);
  sigma_y ~ normal(0, 5);
  mu_x ~ normal(0, 5);
  sigma_x ~ normal(0, 5);
  x ~ normal(mu_x, sigma_x);
  x_star ~ normal(x, sigma_x_star);
  y ~ normal(a + b * x, sigma_y);
}
";

# ╔═╡ 1a3c4fde-75e3-44f5-b6db-b924fcd06412
md"
(f) With the latent ``x`` integrated out, ``(x^*_i, y_i)`` is bivariate normal with mean ``(\mu_x, a + b\mu_x)``, variances ``\sigma_x^2 + \sigma_{x^*}^2`` and ``b^2\sigma_x^2 + \sigma_y^2``, and covariance ``b\sigma_x^2``:
"

# ╔═╡ d51cc028-4c9e-42c4-b96d-c7918ef25cad
stan_meas_err_marg = "
data {
  int<lower=0> N;
  vector[N] x_star;
  vector[N] y;
  real<lower=0> sigma_x_star;
}
parameters {
  real a;
  real b;
  real<lower=0> sigma_y;
  real mu_x;
  real<lower=0> sigma_x;
}
model {
  a ~ normal(0, 5);
  b ~ normal(0, 5);
  sigma_y ~ normal(0, 5);
  mu_x ~ normal(0, 5);
  sigma_x ~ normal(0, 5);
  {
    matrix[2, 2] S = [[square(sigma_x) + square(sigma_x_star), b * square(sigma_x)],
                      [b * square(sigma_x), square(b * sigma_x) + square(sigma_y)]];
    vector[2] m = [mu_x, a + b * mu_x]';
    for (i in 1:N) [x_star[i], y[i]]' ~ multi_normal(m, S);
  }
}
";

# ╔═╡ 7489b354-0e7a-4e2c-bfdc-586a18a8ce0e
begin
	m_me = StanModel("meas_err", stan_meas_err)
	m_me_marg = StanModel("meas_err_marg", stan_meas_err_marg)
	function me_data(σs; n = 1000, seed = 14)
		rng = Xoshiro(seed)
		x = 10 .* rand(rng, n) .- 5
		(N = n, x_star = x .+ σs .* randn(rng, n), y = 0.2 .+ 0.3 .* x .+ 0.5 .* randn(rng, n), sigma_x_star = σs)
	end
	me_results = vcat(map([1.0, 2.0, 5.0, 10.0, 20.0]) do σs
		d = me_data(σs)
		f1 = stan(m_me, Sample(); data = d, seed = 14)
		f2 = stan(m_me_marg, Sample(); data = d, seed = 14)
		vcat(insertcols!(diagnostics(f1, ["b", "sigma_y"]), 1, :sigma_x_star => σs, :model => "latent x"),
			insertcols!(diagnostics(f2, ["b", "sigma_y"]), 1, :sigma_x_star => σs, :model => "marginalized"))
	end...)
end

# ╔═╡ 89a3f07f-1761-4611-ba1b-c140de711e5b
md"
(c, d) With ``\sigma_{x^*} = 1`` or 2 the latent-variable model recovers ``a = 0.2``, ``b = 0.3``, ``\sigma_y = 0.5``. (e) As ``\sigma_{x^*}`` grows, each latent ``x_i`` is informed less by ``x^*_i`` and more by ``y_i``, through ``b``: the posterior of ``\sigma_y`` and the 1000 latent ``x_i`` becomes funnel-like (when ``\sigma_y`` is small the ``x_i`` are pinned to ``(y_i - a)/b``), and mixing degrades: low ESS for ``\sigma_y``, divergences. (f) Integrating out ``x`` removes the 1000 latent parameters and the funnel; the marginalized model mixes well at all noise levels (``\hat{R} \approx 1``, ESS in the hundreds or more), with a few divergent transitions where ``\sigma_y \to 0``; with large ``\sigma_{x^*}`` the data say little about ``\sigma_y``. Both models also drift away from ``b = 0.3`` for large ``\sigma_{x^*}``: the latent ``x`` were drawn from a uniform distribution, but the model assumes a normal one, and the more the inference relies on that population model, the more the misspecification shows.
"

# ╔═╡ Cell order:
# ╠═2420513b-ed7a-445b-8c25-1d19ef3dcae9
# ╠═e4c46d3f-bf44-4ae1-9db6-3a924a6b43d3
# ╠═637db62f-18aa-4a1b-aaf9-46317a72ee35
# ╟─6d5162e0-9d80-4f5d-849d-da24e480e161
# ╟─5c7fc4ed-25a9-4f78-bbd4-03a503e695ff
# ╠═0bd16e12-59f7-407f-9d0e-5d1bddfe6d04
# ╟─0731d802-88d5-4583-9209-06bf04ec1b0d
# ╠═0314e58c-f401-45e2-a291-32e46505430d
# ╟─b3e43d11-99b3-4b32-bf04-844049b0ae9c
# ╠═b58f977f-546a-4138-8b25-dd8dc298391e
# ╠═4c208ae8-93be-47a7-9803-88baee7bc899
# ╟─b6dd1cc4-6766-4c34-86e9-60fe462c40e5
# ╟─76d01670-561f-4e6b-8a21-a2bbe1b63abe
# ╠═c19ba9fc-7618-4c2b-ac70-3b040bfc3223
# ╠═9e1e1bd8-e8ef-4e11-85e0-45323fdb5e6d
# ╠═1eab1913-1a9a-48f0-badd-e085344085db
# ╟─7a90b5da-9161-4e32-9b9b-eb4210b451dd
# ╠═5ae64880-2460-43b5-81ca-d20024aba75f
# ╟─7a7a8dee-18b1-48d9-aa20-49cab895930b
# ╠═76a35a4f-c4e3-4c7e-9bd2-f2213653cede
# ╟─4ab48edf-ad3e-492f-925e-529277b3ca38
# ╟─9c8520b6-f0f7-484f-a0c8-2d20e8b00d1c
# ╠═4685ac51-a024-4963-a216-971aa75fca9c
# ╟─360a7b89-b6b0-456e-832c-d33f7829095a
# ╟─a1f482d8-60cc-4749-b03d-722fe88e6969
# ╠═87fa6cae-1e0d-41e9-b3fd-6091bf8d1f7a
# ╠═92b0256e-5c94-4f6c-9b5f-27f66d015eff
# ╟─bacde123-016a-48f7-813e-3ca7f2aa47f8
# ╠═6121fd49-5919-4bb2-b10e-305c719e9f78
# ╟─59453b1c-938c-4764-8f67-1bb8fb98ca8b
# ╟─5f634340-3ccb-4a36-aad0-b437aeedbb9c
# ╠═32a3d04b-1b33-4c37-8a79-2a860f9c5cc5
# ╟─74f1b59c-82a0-4968-9c9a-58126fa8a47f
# ╟─004cfaa1-68de-419a-9059-3e5b195d7157
# ╠═5e97fd19-9bb4-4ba7-a671-05e6cbebb10c
# ╟─1a3c4fde-75e3-44f5-b6db-b924fcd06412
# ╠═d51cc028-4c9e-42c4-b96d-c7918ef25cad
# ╠═7489b354-0e7a-4e2c-bfdc-586a18a8ce0e
# ╟─89a3f07f-1761-4611-ba1b-c140de711e5b
