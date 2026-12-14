### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 2ccb8462-23cf-4fae-894d-d9da5368f2e6
using Pkg

# ╔═╡ ab8f7627-8816-4408-9a84-cfd314ec4aa8
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ b3573e2e-c8b4-4332-9caf-bdb13301d159
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 1295902d-8a85-4a77-880b-91c8a2cdeb4d
md" ## Chapter 12.4 - Diagnosing and fixing problems with fitting: using modeling ideas to address computing problems."

# ╔═╡ 6d4558ee-358e-4d5e-abbd-66c02c2e3f48
md" ##### Set page layout for notebook."

# ╔═╡ 7f9a7c88-14d5-4242-9d6a-d1600bb92e89
notebook_layout()

# ╔═╡ 474a84a3-e47e-4ff3-81c1-3ab7c7c77d76
md"""
Section 12.4 of the book: the sum of declining exponentials (model 12.2, Figure 12.14) fitted with and without prior information, and how adding data changes the geometry of the posterior (Figure 12.15), with the Lotka-Volterra model and Hudson Bay lynx and hare data of `misc/chapter_12/section_12_04` (`underdetermined.R`, `lotka-volterra.stan`).
"""

# ╔═╡ cf508fab-fd95-4901-b236-ce05b70dd972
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

# ╔═╡ ddeda84b-fd4c-4cda-b98e-92de66d1792a
md" ### Adding prior information: the sum of declining exponentials."

# ╔═╡ c53f27f8-ffd4-4e0a-8864-a83d2a966818
md"
``y_i = (a_1 e^{-b_1 x_i} + a_2 e^{-b_2 x_i}) e^{\epsilon_i}``, ``\epsilon_i \sim \text{normal}(0, \sigma)``, with ``a``, ``\sigma`` positive and ``0 < b_1 < b_2``. 1000 points with ``x`` evenly spaced on (0, 10), ``a = (1.0, 0.8)``, ``\sigma = 0.2``. The Stan program has flat priors, or normal(0, `s`) priors on all parameters:
"

# ╔═╡ 5ebdb90b-e41b-481f-a67e-9912eda97113
stan_sum_exp = "
data {
  int<lower=0> N;
  vector[N] x;
  vector<lower=0>[N] y;
  int<lower=0, upper=1> use_prior;
  real<lower=0> prior_scale;
}
parameters {
  vector<lower=0>[2] a;
  positive_ordered[2] b;
  real<lower=0> sigma;
}
model {
  if (use_prior) {
    a ~ normal(0, prior_scale);
    b ~ normal(0, prior_scale);
    sigma ~ normal(0, prior_scale);
  }
  y ~ lognormal(log(a[1] * exp(-b[1] * x) + a[2] * exp(-b[2] * x)), sigma);
}
";

# ╔═╡ 65eb7349-1d7a-4093-ba93-fe8f687ace66
begin
	m_sum_exp = StanModel("sum_exp", stan_sum_exp)
	function sum_exp_data(b; a = [1.0, 0.8], σ = 0.2, N = 1000, xmax = 10, seed = 129)
		rng = Xoshiro(seed)
		x = collect(range(0, xmax; length = N))
		y = (a[1] .* exp.(-b[1] .* x) .+ a[2] .* exp.(-b[2] .* x)) .* exp.(σ .* randn(rng, N))
		(N = N, x = x, y = y)
	end
	d_far = sum_exp_data([0.1, 2.0])
	d_near = sum_exp_data([0.1, 0.2])
	vars_se = ["a.1", "a.2", "b.1", "b.2", "sigma"]
	fit_far = stan(m_sum_exp, Sample(); data = merge(d_far, (use_prior = 0, prior_scale = 1.0)), seed = 10)
	diagnostics(fit_far, vars_se)
end

# ╔═╡ b1ef9b48-1eca-4dfb-9bbe-becd2f86ea76
md" With ``(b_1, b_2) = (0.1, 0.2)`` and flat priors:"

# ╔═╡ 6483173f-6b02-471f-9f43-d6f057f0391e
begin
	fit_near_flat = stan(m_sum_exp, Sample(); data = merge(d_near, (use_prior = 0, prior_scale = 1.0)), seed = 10)
	diagnostics(fit_near_flat, vars_se)
end

# ╔═╡ f2ed419d-8ec4-4e46-8343-009b00c988d4
md" And with normal(0, 1) priors on all parameters, which regularize the fit: ``b_2`` stays finite and the diagnostics are much better, though a few divergent transitions remain where the two components trade places (``a_2 \to 0``):"

# ╔═╡ b45d4532-6552-4ffd-bbc7-e79fe9b043c0
begin
	fit_near_prior = stan(m_sum_exp, Sample(); data = merge(d_near, (use_prior = 1, prior_scale = 1.0)), seed = 10)
	diagnostics(fit_near_prior, vars_se)
end

# ╔═╡ a2ddc15c-66e9-48ef-8431-9911f1dc9bea
md" #### Figure 12.14: the simulated data and true curves; on the right also ``y = 1.8 e^{-0.135 x}``."

# ╔═╡ 8518f6b7-6257-4d53-8590-edf6833581b5
let
	f = Figure(; size = (1000, 380))
	for (j, (d, b, title)) in enumerate([(d_far, [0.1, 2.0], "y = (a₁e^(-0.1x) + a₂e^(-2x)) × error"), (d_near, [0.1, 0.2], "y = (a₁e^(-0.1x) + a₂e^(-0.2x)) × error")])
		ax = Axis(f[1, j]; title, xlabel = "x", ylabel = "y")
		scatter!(ax, d.x, d.y; markersize = 3, color = (:black, 0.4))
		lines!(ax, d.x, exp.(-b[1] .* d.x) .+ 0.8 .* exp.(-b[2] .* d.x); color = :red, linewidth = 2)
		j == 2 && lines!(ax, d.x, 1.8 .* exp.(-0.135 .* d.x); color = :blue, linestyle = :dot, linewidth = 2)
	end
	f
end

# ╔═╡ 9e53d7fc-89ec-4dce-b64c-32dbaeb4614b
md" ### Adding data."

# ╔═╡ 81ae7108-6a3f-4a14-9e7d-774ebd9d2c06
md"
#### Figure 12.15a: the likelihood of ``\mu`` and ``\log \sigma`` for ``N = 1, 2, 8`` observations of a unit normal (the observations of `underdetermined.R`).
"

# ╔═╡ 4c44c53d-e485-49ce-bc4a-2de0717de72b
let
	y = [-0.6906332, 1.2873201, -1.6422984, 2.0089285, 0.1347772, -0.8905993, -1.5295488, -0.8171846]
	mus = range(-3, 3; length = 200); ls = range(-2, 2; length = 200)
	f = Figure(; size = (1100, 330))
	for (j, n) in enumerate([1, 2, 8])
		ll = [sum(logpdf.(Normal(m, exp(l)), y[1:n])) for m in mus, l in ls]
		ax = Axis(f[1, j]; title = "N = $n", xlabel = "mu", ylabel = j == 1 ? "log(sigma)" : "")
		contour!(ax, mus, ls, exp.(ll .- maximum(ll)); levels = 0.05:0.1:0.95)
	end
	f
end

# ╔═╡ 35588b9b-da63-4163-b911-e6b06c4fda5e
md"
For ``N = 1`` the likelihood is unbounded as ``\sigma \to 0``; for ``N = 2`` it is still funnel-like; with 8 observations the funnel is mostly gone. (`underdetermined.R` has a typo that merges four of the eight values into one sum; here they are kept separate.)
"

# ╔═╡ 6b650a1c-a048-4927-bc13-3ea347e71861
md" #### The Lotka-Volterra model with the first 5, 8 and all 20 years of lynx and hare data after 1900."

# ╔═╡ ac495179-1286-41e5-af20-4d712651b86a
lynx_hare = CSV.read(bw_datadir("lynx_hare", "lynx_hare.csv"), DataFrame)

# ╔═╡ bcc922c3-1242-43d5-8742-0449c6224604
stan_lotka_volterra = "
functions {
  vector dz_dt(real t, vector z, real alpha, real beta, real gamma, real delta) {
    real u = z[1];
    real v = z[2];
    real du_dt = (alpha - beta * v) * u;
    real dv_dt = (-gamma + delta * u) * v;
    return to_vector({ du_dt, dv_dt });
  }
}
data {
  int<lower=0> N;
  array[N] real ts;
  array[2] real y_init;
  array[N, 2] real<lower=0> y;
}
parameters {
  array[4] real<lower=0> theta;
  array[2] real<lower=0> z_init;
  array[2] real<lower=0> sigma;
}
transformed parameters {
  array[N] vector[2] z = ode_rk45_tol(dz_dt, to_vector(z_init), 0, ts, 1e-5, 1e-3, 500,
                                      theta[1], theta[2], theta[3], theta[4]);
}
model {
  theta[{1, 3}] ~ normal(1, 0.5);
  theta[{2, 4}] ~ normal(0.05, 0.05);
  sigma ~ lognormal(-1, 1);
  z_init ~ lognormal(log(10), 1);
  for (k in 1:2) {
    y_init[k] ~ lognormal(log(z_init[k]), sigma[k]);
    for (n in 1:N)
      y[n, k] ~ lognormal(log(z[n][k]), sigma[k]);
  }
}
";

# ╔═╡ ee6b3e2b-38b0-4f7c-8746-0a363edfde50
begin
	m_lv = StanModel("lotka_volterra", stan_lotka_volterra)
	lv_data(N) = (N = N, ts = collect(1.0:N), y_init = [lynx_hare.Hare[1], lynx_hare.Lynx[1]],
		y = hcat(lynx_hare.Hare[2:N + 1], lynx_hare.Lynx[2:N + 1]))
	fits_lv = Dict(N => stan(m_lv, Sample(); data = lv_data(N), init = 0.1, seed = 11) for N in [5, 8, 20])
	vcat([insertcols!(diagnostics(fits_lv[N], ["theta.1", "sigma.1"]), 1, :years => N + 1) for N in [5, 8, 20]]...)
end

# ╔═╡ 8c21b632-6866-4be0-8246-5d35df559e06
md" #### Figure 12.15b: ``\log \theta_1`` and ``\log \sigma_1`` with 6, 9 and 21 data points, divergent transitions in red."

# ╔═╡ df076048-9bb5-4e39-8774-b96d348ea1e5
let
	f = Figure(; size = (1100, 360))
	for (j, N) in enumerate([5, 8, 20])
		p = DataFrame(fits_lv[N])
		ax = Axis(f[1, j]; title = "N = $(N + 1)", xlabel = "log(theta[1])", ylabel = j == 1 ? "log(sigma[1])" : "")
		ok = p.divergent__ .== 0
		scatter!(ax, log.(p[ok, "theta.1"]), log.(p[ok, "sigma.1"]); markersize = 3, color = (:steelblue, 0.4))
		scatter!(ax, log.(p[.!ok, "theta.1"]), log.(p[.!ok, "sigma.1"]); markersize = 7, color = :red, marker = :diamond)
	end
	f
end

# ╔═╡ ea4848ff-ec3a-4269-8802-bde390d05281
md"
With few data points the posterior has a funnel between the prey growth rate and the measurement scale, which the sampler cannot fully explore; with all data it is well behaved.
"

# ╔═╡ Cell order:
# ╠═2ccb8462-23cf-4fae-894d-d9da5368f2e6
# ╠═ab8f7627-8816-4408-9a84-cfd314ec4aa8
# ╠═b3573e2e-c8b4-4332-9caf-bdb13301d159
# ╟─1295902d-8a85-4a77-880b-91c8a2cdeb4d
# ╟─6d4558ee-358e-4d5e-abbd-66c02c2e3f48
# ╠═7f9a7c88-14d5-4242-9d6a-d1600bb92e89
# ╟─474a84a3-e47e-4ff3-81c1-3ab7c7c77d76
# ╠═cf508fab-fd95-4901-b236-ce05b70dd972
# ╟─ddeda84b-fd4c-4cda-b98e-92de66d1792a
# ╟─c53f27f8-ffd4-4e0a-8864-a83d2a966818
# ╠═5ebdb90b-e41b-481f-a67e-9912eda97113
# ╠═65eb7349-1d7a-4093-ba93-fe8f687ace66
# ╟─b1ef9b48-1eca-4dfb-9bbe-becd2f86ea76
# ╠═6483173f-6b02-471f-9f43-d6f057f0391e
# ╟─f2ed419d-8ec4-4e46-8343-009b00c988d4
# ╠═b45d4532-6552-4ffd-bbc7-e79fe9b043c0
# ╟─a2ddc15c-66e9-48ef-8431-9911f1dc9bea
# ╠═8518f6b7-6257-4d53-8590-edf6833581b5
# ╟─9e53d7fc-89ec-4dce-b64c-32dbaeb4614b
# ╟─81ae7108-6a3f-4a14-9e7d-774ebd9d2c06
# ╠═4c44c53d-e485-49ce-bc4a-2de0717de72b
# ╟─35588b9b-da63-4163-b911-e6b06c4fda5e
# ╟─6b650a1c-a048-4927-bc13-3ea347e71861
# ╠═ac495179-1286-41e5-af20-4d712651b86a
# ╠═bcc922c3-1242-43d5-8742-0449c6224604
# ╠═ee6b3e2b-38b0-4f7c-8746-0a363edfde50
# ╟─8c21b632-6866-4be0-8246-5d35df559e06
# ╠═df076048-9bb5-4e39-8774-b96d348ea1e5
# ╟─ea4848ff-ec3a-4269-8802-bde390d05281
