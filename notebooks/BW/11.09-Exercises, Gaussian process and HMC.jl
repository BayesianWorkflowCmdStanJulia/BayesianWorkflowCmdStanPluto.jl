### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 1ab56341-90ab-4f43-99da-1506cefa5687
using Pkg

# ╔═╡ cc25621f-f3d5-41dd-9695-ff16214a5be2
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 4a760ef8-0e78-4c05-beaa-4fac804baff9
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 2dfbfc88-5d91-4558-b687-f2e997972bab
md" ## Chapter 11.8 - Fitting statistical models: exercises 11.3, 11.4, 11.6 and 11.7."

# ╔═╡ c4bf4b3e-cfdf-4b79-9804-9380ee792e32
md" ##### Set page layout for notebook."

# ╔═╡ c330821d-a5b4-48c7-9a76-81d9d258bb69
notebook_layout()

# ╔═╡ 4e88e1cd-76bb-4d58-9948-8d84673878be
md"""
Worked versions of exercises 11.3 and 11.4 (a Gaussian process for the share of people knowing someone gay, by age and sex, in the 2004 National Annenberg Election Survey) and 11.6 and 11.7 (a Hamiltonian Monte Carlo sampler written in Julia).
"""

# ╔═╡ e20f6320-c164-46bc-9b72-af3272180c44
md" ### Exercise 11.3: a Gaussian process by age and sex."

# ╔═╡ 8d7b05c1-28a6-4254-94d8-444353f72880
begin
	naes = CSV.read(bw_datadir("naes04", "naes04.csv"), DataFrame; missingstring = "NA")
	know = dropmissing(naes[:, [:age, :gender, :gayKnowSomeone]])
	(respondents = nrow(naes), with_answer = nrow(know), ages = extrema(know.age))
end

# ╔═╡ ae7f446b-69a5-480a-9c1d-57d472f31b8a
function aggregate_ages(df, binwidth)
	d = transform(df, :age => (a -> binwidth == 1 ? a : 20 .+ binwidth .* floor.(Int, (a .- 18) ./ binwidth)) => :agebin)
	g = combine(groupby(d, [:agebin, :gender]), :gayKnowSomeone => (k -> count(==("Yes"), k)) => :y, nrow => :n)
	ages = sort(unique(g.agebin))
	n = zeros(Int, length(ages), 2); y = zeros(Int, length(ages), 2)
	for r in eachrow(g)
		j = findfirst(==(r.agebin), ages); s = r.gender == "Female" ? 1 : 2
		n[j, s] = r.n; y[j, s] = r.y
	end
	(ages = ages, n = n, y = y)
end;

# ╔═╡ 1368135f-dfdb-45c0-a558-46c5fd943e5c
agg5 = aggregate_ages(know, 5);

# ╔═╡ 80d19634-996c-40ac-9a05-8a52697d1f78
md"
(a) With age bins ``j = 1, \dots, J`` (centered and in decades, ``x_j = (\text{age}_j - 50)/10``) and sex ``s`` (1 = female, 2 = male), ``y_{js}`` of ``n_{js}`` respondents know someone gay:

``y_{js} \sim \text{binomial}(n_{js}, \text{logit}^{-1}(f_{js}))``, ``f_{\cdot s} = \mu_s + g_s``, ``g_s \sim \text{GP}(0, k)``, ``k(x, x') = \alpha^2 \exp(-(x - x')^2/(2\rho^2))``,

``\mu_s \sim \text{normal}(0, 2)``, ``\rho \sim \text{inv-gamma}(5, 5)``, ``\alpha \sim \text{normal}^+(0, 1)``.

With the noncentered parameterization ``g_s = L z_s``, ``L L^T = K``, ``z_s \sim \text{normal}(0, I)``, the unnormalized joint posterior density is

``p(\mu, \rho, \alpha, z | y) \propto \prod_s \text{normal}(\mu_s|0, 2) \, \text{inv-gamma}(\rho|5, 5) \, \text{normal}^+(\alpha|0, 1) \prod_{s} \text{normal}(z_s|0, I) \prod_{j,s} \text{logit}^{-1}(f_{js})^{y_{js}} (1 - \text{logit}^{-1}(f_{js}))^{n_{js} - y_{js}}``.
"

# ╔═╡ 0c285b4a-06d0-4d09-bc16-a634771e2c43
stan_gp = "
data {
  int<lower=1> J;
  array[J] real x;
  array[J, 2] int<lower=0> n;
  array[J, 2] int<lower=0> y;
}
parameters {
  vector[2] mu;
  real<lower=0> rho;
  real<lower=0> alpha;
  matrix[J, 2] z;
}
transformed parameters {
  matrix[J, 2] f;
  {
    matrix[J, J] K = add_diag(gp_exp_quad_cov(x, alpha, rho), 1e-8);
    matrix[J, J] L = cholesky_decompose(K);
    for (s in 1:2) f[:, s] = mu[s] + L * z[:, s];
  }
}
model {
  mu ~ normal(0, 2);
  rho ~ inv_gamma(5, 5);
  alpha ~ normal(0, 1);
  to_vector(z) ~ std_normal();
  for (s in 1:2) y[:, s] ~ binomial_logit(n[:, s], f[:, s]);
}
generated quantities {
  matrix[J, 2] p = inv_logit(f);
}
";

# ╔═╡ 0a233a90-14c4-41d6-8d1c-3d969473ff21
md"
(b) The log of the unnormalized posterior density in Julia, on Stan's unconstrained scale (``\log \rho``, ``\log \alpha``, including the log Jacobian):
"

# ╔═╡ 7464f913-db99-4d2d-be96-4e422e87b17c
function log_post(mu, log_rho, log_alpha, Z; x, n, y)
	rho, alpha = exp(log_rho), exp(log_alpha)
	K = [alpha^2 * exp(-(a - b)^2 / (2rho^2)) for a in x, b in x] + 1e-8I
	F = mu' .+ cholesky(Symmetric(K)).L * Z
	lp = sum(logpdf.(Normal(0, 2), mu)) + logpdf(InverseGamma(5, 5), rho) +
		logpdf(truncated(Normal(0, 1); lower = 0), alpha) + sum(logpdf.(Normal(), Z))
	lp += sum(@. y * F - n * log1p(exp(F)))
	lp + log_rho + log_alpha
end;

# ╔═╡ 15699090-ed96-4f65-a4a5-0d6c896b98f9
md" (c) The fit:"

# ╔═╡ a58a0e01-e91e-405a-b214-d3eabfd4a750
begin
	m_gp = StanModel("naes_gp", stan_gp)
	gp_data(a) = (J = length(a.ages), x = (a.ages .- 50) ./ 10, n = a.n, y = a.y)
	fit_gp5 = stan(m_gp, Sample(); data = gp_data(agg5), seed = 113)
	fit_summary(fit_gp5, [:mu, :rho, :alpha])
end

# ╔═╡ e3d01309-e92d-4216-828c-b18e68ea41d5
md"
A check of `log_post` against Stan: Stan's `lp__` drops constants, so differences between draws must agree.
"

# ╔═╡ 072c9e3b-9c76-4d19-beed-57a13d36e4aa
let
	df = DataFrame(fit_gp5)
	J = length(agg5.ages)
	d = gp_data(agg5)
	lpj = map(1:20) do i
		Z = [df[i, "z.$j.$s"] for j in 1:J, s in 1:2]
		log_post([df[i, "mu.1"], df[i, "mu.2"]], log(df[i, "rho"]), log(df[i, "alpha"]), Z; x = d.x, n = d.n, y = d.y)
	end
	maximum(abs.((lpj .- lpj[1]) .- (df.lp__[1:20] .- df.lp__[1])))
end

# ╔═╡ 100218dd-b9b9-43ae-8ef2-d91a42bc3579
md" (d) The estimated share knowing someone gay, with 50% and 90% intervals, and the data:"

# ╔═╡ d19ca8f6-05ab-46a9-8fa7-b8bed2078a5a
function plot_gp(fit, a; title = "")
	post = posterior_df(fit)
	J = length(a.ages)
	f = Figure(; size = (900, 400))
	ax = Axis(f[1, 1]; title, xlabel = "Age", ylabel = "Share who know someone gay")
	for (s, label, color) in [(1, "women", :red), (2, "men", :blue)]
		P = [post[:, "p.$j.$s"] for j in 1:J]
		band!(ax, a.ages, quantile.(P, 0.05), quantile.(P, 0.95); color = (color, 0.15))
		band!(ax, a.ages, quantile.(P, 0.25), quantile.(P, 0.75); color = (color, 0.3))
		lines!(ax, a.ages, median.(P); color, label)
		ok = a.n[:, s] .> 0
		scatter!(ax, a.ages[ok], a.y[ok, s] ./ a.n[ok, s]; color, markersize = 5)
	end
	axislegend(ax; position = :rt)
	f
end;

# ╔═╡ 0bf74deb-4f4d-4351-9768-5edbf0fbe136
plot_gp(fit_gp5, agg5; title = "5-year age bins")

# ╔═╡ 6399c821-df88-433f-801b-4c9a10ae4caa
md" ### Exercise 11.4: single-year ages."

# ╔═╡ a7292012-1180-45ac-8d88-21ef0cf2e5e1
agg1 = aggregate_ages(know, 1); (bins = length(agg1.ages), smallest_n = minimum(sum(agg1.n; dims = 2)))

# ╔═╡ 4a881804-4cef-47e0-b92f-5858ca6de27a
md"
With about 75 ages the Gaussian process is still small enough for MCMC (a 75 × 75 Cholesky factor per gradient), though it takes about a minute. Pathfinder, a fast approximate method, takes a few seconds; its shares are within about 0.07 of the MCMC medians, but it underestimates the length scale ``\rho``, so it is a good start or a quick look rather than the final fit:
"

# ╔═╡ 695bf185-2dd5-4d3b-a51b-608adb2328cc
begin
	t_mcmc = @elapsed fit_gp1 = stan(m_gp, Sample(); data = gp_data(agg1), seed = 114)
	t_pf = @elapsed fit_pf1 = stan(m_gp, Pathfinder(); data = gp_data(agg1), seed = 114)
	pm, pp = posterior_df(fit_gp1), posterior_df(fit_pf1)
	(seconds_mcmc = t_mcmc, seconds_pathfinder = t_pf,
	 rho_mcmc = median(pm.rho), rho_pathfinder = median(pp.rho),
	 max_abs_diff_median_p = maximum(abs(median(pm[:, c]) - median(pp[:, c])) for c in names(pm, r"^p\.")),
	 rhat_max = maximum(rhat(draws_matrix(fit_gp1, v)) for v in ["mu.1", "mu.2", "rho", "alpha"]))
end

# ╔═╡ 347b7cd8-dd6c-4aa4-8271-fbefb133d9ae
plot_gp(fit_gp1, agg1; title = "Single-year ages (MCMC)")

# ╔═╡ e00844ee-49c1-4995-91cb-dd2fa7067274
md"
Women and younger people more often know someone gay; the share falls steeply after about age 50.
"

# ╔═╡ 580d9109-cf38-4550-a231-81d41291c1d3
md" ### Exercise 11.6: a Hamiltonian Monte Carlo sampler."

# ╔═╡ 04ab758e-8d92-4b39-ba48-5e026d67ee7c
function hmc(rng, logp, grad, θ0; ϵ, L, n_iter, jitter = false)
	d = length(θ0)
	θ = copy(θ0)
	draws = zeros(n_iter, d)
	n_grad = 0
	accepted = 0
	for it in 1:n_iter
		p = randn(rng, d)
		Lit = jitter ? rand(rng, 1:L) : L
		θn, pn = copy(θ), p .+ ϵ / 2 .* grad(θ)
		for l in 1:Lit
			θn .+= ϵ .* pn
			g = grad(θn)
			pn .+= (l == Lit ? ϵ / 2 : ϵ) .* g
		end
		n_grad += Lit + 1
		if log(rand(rng)) < logp(θn) - sum(abs2, pn) / 2 - logp(θ) + sum(abs2, p) / 2
			θ = θn
			accepted += 1
		end
		draws[it, :] = θ
	end
	(draws = draws, n_grad = n_grad, accept = accepted / n_iter)
end;

# ╔═╡ 049527aa-f04b-463b-8d1f-8e9330a86c44
md" (b) A standard normal target, 4 chains:"

# ╔═╡ dce6fda4-5c10-410f-8a57-843351eadf0a
let
	rng = Xoshiro(116)
	r = [hmc(rng, θ -> -θ[1]^2 / 2, θ -> -θ, [4 * rand(rng) - 2]; ϵ = 0.1, L = 20, n_iter = 2000) for _ in 1:4]
	x = reduce(hcat, [c.draws[1001:end, 1] for c in r])
	(mean = mean(x), sd = std(vec(x)), rhat = rhat(x), ess_bulk = ess_bulk(x), acceptance = mean(c.accept for c in r))
end

# ╔═╡ 09ba1cda-2f8d-4c64-85bb-95e7beeddb8b
md" ### Exercise 11.7: a 5-dimensional normal target."

# ╔═╡ a2e45f1f-5b3a-48f1-8ca0-826e8e9055d6
md"
The covariance matrix as printed is not symmetric; swapping its last two rows makes it symmetric and positive definite, and that is the matrix used here.
"

# ╔═╡ 76e367bd-fc59-47e4-ad10-8d4767b45d1a
begin
	Σ = [2.82 2.71 0.18 2.42 -1.87;
	     2.71 7.35 -4.02 -1.17 -1.05;
	     0.18 -4.02 8.85 1.64 3.81;
	     2.42 -1.17 1.64 5.94 -3.95;
	     -1.87 -1.05 3.81 -3.95 6.40]
	Σinv = inv(Σ)
	logp5(θ) = -dot(θ, Σinv * θ) / 2
	grad5(θ) = -(Σinv * θ)
	(symmetric = issymmetric(Σ), eigenvalues = eigvals(Σ))
end

# ╔═╡ 4961cea4-54f7-48ff-91ec-3552c998317e
function run_hmc5(L; jitter = false, seed = 117, ϵ = 0.05)
	rng = Xoshiro(seed)
	chains = [hmc(rng, logp5, grad5, 4 .* rand(rng, 5) .- 2; ϵ, L, n_iter = 1000, jitter) for _ in 1:4]
	draws = [reduce(hcat, [c.draws[501:end, i] for c in chains]) for i in 1:5]
	(draws = draws, n_grad = sum(c.n_grad for c in chains), accept = mean(c.accept for c in chains))
end;

# ╔═╡ 8bf9b1d6-a006-402c-bc42-276224dcb05d
md" (a, b) ``\epsilon = 0.05``, ``L = 10``, 1000 iterations per chain, half discarded as warmup:"

# ╔═╡ 18922653-589d-4b3a-a7ac-9fa274229a4a
begin
	h10 = run_hmc5(10)
	DataFrame(map(1:5) do i
		x = h10.draws[i]
		v = vec(x)
		(dim = i, true_sd = sqrt(Σ[i, i]), mean = mean(v), median = median(v), sd = std(v),
		 q5 = quantile(v, 0.05), q95 = quantile(v, 0.95), rhat = rhat(x), ess_bulk = ess_bulk(x))
	end)
end

# ╔═╡ 2093a943-6373-4186-81ce-8b5a02c49009
md"
With ``L = 10`` a trajectory has length ``0.5``, far shorter than the scale of the distribution (sd up to 3): the chain moves like a random walk, ``\hat{R}`` is far from 1 and the ESS small.

(c, d) Longer trajectories: ``L = 80``, ``L^*`` with ``L^*\epsilon = 2.25 \max_i \Sigma_{ii}`` as printed (``L^* = 398``), and ``L`` drawn uniformly from ``1, \dots, L^*`` at each iteration:
"

# ╔═╡ e6743efe-2dfc-4018-a5c1-f69b1282e056
begin
	Lstar = round(Int, 2.25 * maximum(diag(Σ)) / 0.05)
	DataFrame(map([(10, false), (80, false), (Lstar, false), (Lstar, true)]) do (L, jit)
		h = L == 10 && !jit ? h10 : run_hmc5(L; jitter = jit)
		ess = [ess_bulk(x) for x in h.draws]
		(L = L, jitter = jit, max_rhat = maximum(rhat.(h.draws)), min_ess = minimum(ess),
		 min_ess_per_1000_grad = 1000 * minimum(ess) / h.n_grad, acceptance = h.accept)
	end)
end

# ╔═╡ 0f1a1a25-64a9-481f-b0d2-ededa53c6d51
md"
Longer trajectories mix far better per iteration. A fixed ``L^*`` can still be inefficient for some dimensions, because a fixed trajectory length can return close to its starting point for some combinations of scales (periodicity); jittering the length removes that and gives the best ESS per gradient here.
"

# ╔═╡ Cell order:
# ╠═1ab56341-90ab-4f43-99da-1506cefa5687
# ╠═cc25621f-f3d5-41dd-9695-ff16214a5be2
# ╠═4a760ef8-0e78-4c05-beaa-4fac804baff9
# ╟─2dfbfc88-5d91-4558-b687-f2e997972bab
# ╟─c4bf4b3e-cfdf-4b79-9804-9380ee792e32
# ╠═c330821d-a5b4-48c7-9a76-81d9d258bb69
# ╟─4e88e1cd-76bb-4d58-9948-8d84673878be
# ╟─e20f6320-c164-46bc-9b72-af3272180c44
# ╠═8d7b05c1-28a6-4254-94d8-444353f72880
# ╠═ae7f446b-69a5-480a-9c1d-57d472f31b8a
# ╠═1368135f-dfdb-45c0-a558-46c5fd943e5c
# ╟─80d19634-996c-40ac-9a05-8a52697d1f78
# ╠═0c285b4a-06d0-4d09-bc16-a634771e2c43
# ╟─0a233a90-14c4-41d6-8d1c-3d969473ff21
# ╠═7464f913-db99-4d2d-be96-4e422e87b17c
# ╟─15699090-ed96-4f65-a4a5-0d6c896b98f9
# ╠═a58a0e01-e91e-405a-b214-d3eabfd4a750
# ╟─e3d01309-e92d-4216-828c-b18e68ea41d5
# ╠═072c9e3b-9c76-4d19-beed-57a13d36e4aa
# ╟─100218dd-b9b9-43ae-8ef2-d91a42bc3579
# ╠═d19ca8f6-05ab-46a9-8fa7-b8bed2078a5a
# ╠═0bf74deb-4f4d-4351-9768-5edbf0fbe136
# ╟─6399c821-df88-433f-801b-4c9a10ae4caa
# ╠═a7292012-1180-45ac-8d88-21ef0cf2e5e1
# ╟─4a881804-4cef-47e0-b92f-5858ca6de27a
# ╠═695bf185-2dd5-4d3b-a51b-608adb2328cc
# ╠═347b7cd8-dd6c-4aa4-8271-fbefb133d9ae
# ╟─e00844ee-49c1-4995-91cb-dd2fa7067274
# ╟─580d9109-cf38-4550-a231-81d41291c1d3
# ╠═04ab758e-8d92-4b39-ba48-5e026d67ee7c
# ╟─049527aa-f04b-463b-8d1f-8e9330a86c44
# ╠═dce6fda4-5c10-410f-8a57-843351eadf0a
# ╟─09ba1cda-2f8d-4c64-85bb-95e7beeddb8b
# ╟─a2e45f1f-5b3a-48f1-8ca0-826e8e9055d6
# ╠═76e367bd-fc59-47e4-ad10-8d4767b45d1a
# ╠═4961cea4-54f7-48ff-91ec-3552c998317e
# ╟─8bf9b1d6-a006-402c-bc42-276224dcb05d
# ╠═18922653-589d-4b3a-a7ac-9fa274229a4a
# ╟─2093a943-6373-4186-81ce-8b5a02c49009
# ╠═e6743efe-2dfc-4018-a5c1-f69b1282e056
# ╟─0f1a1a25-64a9-481f-b0d2-ededa53c6d51
