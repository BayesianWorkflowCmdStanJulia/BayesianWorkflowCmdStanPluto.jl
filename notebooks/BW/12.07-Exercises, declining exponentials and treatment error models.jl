### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ e431f555-e0b7-4b0d-8590-0021951d8210
using Pkg

# ╔═╡ 375bee5d-498f-4fc9-a13b-97ada8f13470
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ a0ceeb47-329c-4719-b109-8854fcdfe305
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 60484c29-8552-4a2c-bdd5-732baf2fa242
md" ## Chapter 12.6 - Diagnosing and fixing problems with fitting: exercises 12.2, 12.3 and 12.8-12.10."

# ╔═╡ b55f9555-2152-49d1-ab13-a23555d01529
md" ##### Set page layout for notebook."

# ╔═╡ 1b23b034-9ecb-465f-99b0-c6f91464f91c
notebook_layout()

# ╔═╡ 668c67f3-4c52-464b-b2ab-cfbcea90cf86
md"""
Worked versions of exercises 12.2 and 12.3 (when the sum of declining exponentials can be fit, and how strong the prior must be) and 12.8-12.10 (treatment error models in before-after studies).
"""

# ╔═╡ 445a6753-10cb-45b8-8bd2-167021049b13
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

# ╔═╡ db596652-2f52-4c54-86a6-bbc556031910
md" ### Exercise 12.2: mapping where the sum of exponentials can be fit."

# ╔═╡ b995dd40-65b9-43c3-854e-3d538559ad88
stan_sum_exp = "
data {
  int<lower=0> N;
  vector[N] x;
  vector<lower=0>[N] y;
  int<lower=0, upper=1> known_b;
  vector[2] b_known;
  int<lower=0, upper=1> use_prior;
  real<lower=0> prior_scale;
}
parameters {
  vector<lower=0>[2] a;
  positive_ordered[known_b ? 0 : 2] b_free;
  real<lower=0> sigma;
}
transformed parameters {
  vector[2] b = known_b ? b_known : b_free;
}
model {
  if (use_prior) {
    a ~ normal(0, prior_scale);
    b_free ~ normal(0, prior_scale);
    sigma ~ normal(0, prior_scale);
  }
  y ~ lognormal(log(a[1] * exp(-b[1] * x) + a[2] * exp(-b[2] * x)), sigma);
}
";

# ╔═╡ 04bfbbb9-5e64-430c-8f00-05008e23e42e
begin
	m_se = StanModel("sum_exp_known", stan_sum_exp)
	function sum_exp_data(a, b, σ; N = 1000, xmax = 10, seed = 15)
		rng = Xoshiro(seed)
		x = collect(range(0, xmax; length = N))
		(N = N, x = x, y = (a[1] .* exp.(-b[1] .* x) .+ a[2] .* exp.(-b[2] .* x)) .* exp.(σ .* randn(rng, N)))
	end
	function sum_exp_fit(a, b, σ; known_b = false, use_prior = false, prior_scale = 1.0, N = 1000, xmax = 10)
		d = merge(sum_exp_data(a, b, σ; N, xmax), (known_b = Int(known_b), b_known = b, use_prior = Int(use_prior), prior_scale = prior_scale))
		fit = stan(m_se, Sample(); data = d, seed = 15)
		s = diagnostics(fit, ["a.1", "a.2", "b.1", "b.2"])
		free = known_b ? (1:2) : (1:4)                 # known b's are constants: no R-hat
		(max_rhat = maximum(s.rhat[free]), min_ess = minimum(s.ess_bulk[free]), divergent = s.divergent[1],
		 a2_mean = s.mean[2], a2_sd = s.sd[2], b2_q5 = s.q5[4], b2_q95 = s.q95[4])
	end
end;

# ╔═╡ 60ffc9ed-d271-4f0a-836b-6402f407c1d7
md"
(a) With ``b = (0.1, 2.0)`` known and flat priors on ``a`` and ``\sigma``, for a range of ``a_2`` (with ``a_1 = 1``) and ``\sigma``:
"

# ╔═╡ 7c8d98f0-e6b4-4dc4-84d8-564ec31973e8
DataFrame([(a2 = a2, sigma = σ, sum_exp_fit([1.0, a2], [0.1, 2.0], σ; known_b = true)...) for a2 in [0.01, 0.1, 0.8], σ in [0.2, 1.0]] |> vec)

# ╔═╡ 270c6242-9d53-4aa4-a1de-e296b2fcbfea
md"
With the ``b``'s known the fit is always stable; only the precision of ``a_2`` changes. When ``a_2`` is small relative to the noise it is not distinguishable from 0, and the positivity constraint pulls its estimate up (0.35 ± 0.22 for a true 0.01 with ``\sigma = 1``).

(b) All parameters free, flat priors, for different ratios ``b_2/b_1``:
"

# ╔═╡ 4381be64-4425-4765-9a6e-2e943a76e963
DataFrame([(b2 = b2, sigma = σ, sum_exp_fit([1.0, 0.8], [0.1, b2], σ)...) for b2 in [0.2, 0.5, 2.0, 10.0], σ in [0.05, 0.2]] |> vec)

# ╔═╡ 0169a5f0-e5b5-433d-b6f7-f742f8aaca29
md"
With flat priors the fit fails only for ``b_2 = 0.2`` with ``\sigma = 0.2``, the book's case: ``b_2`` drifts to infinity, with thousands of divergences. With less noise (``\sigma = 0.05``) even ``b_2 = 0.2`` can be fit, though with low ESS. With ``b_2 = 10`` the fast component shows only in the first few points, so ``b_2`` is uncertain (about 5 to 17 with ``\sigma = 0.2``), but the fit is stable. What matters is whether the data separate the two components: the ratio of the rates relative to the noise.

(c) A larger sample or smaller noise narrows the likelihood and lets a weaker prior suffice; a range of ``x`` that covers both decay scales (``x`` up to several times ``1/b_1``, with points dense enough near 0 to see ``1/b_2``) matters more than the sample size. With fewer points or a narrower range of ``x``, a more precise prior is needed.
"

# ╔═╡ 38f38ef7-b00a-4e63-bebe-25e46cc6a531
md" ### Exercise 12.3: how strong must the prior be for ``b = (0.1, 0.2)``?"

# ╔═╡ 1669adf0-20f3-43cb-8df0-b55504c18a8a
DataFrame([(prior_scale = s, sum_exp_fit([1.0, 0.8], [0.1, 0.2], 0.2; use_prior = true, prior_scale = s)...) for s in [0.25, 0.5, 1.0, 2.0, 5.0, 100.0]])

# ╔═╡ 0b2a2d65-69ae-4d3d-828f-50260d7614b0
md"
With prior scales 0.25 and 0.5 the fit is clean and close to the truth; with 1 there are some divergences; with 2 the chains do not mix. With wider priors the sampler mixes again, but the posterior has moved to another explanation of the data: a fast second component (``b_2`` from about 5 up to more than 100) with a small ``a_2`` that only affects the first few points, while the first component absorbs the rest. What the prior must do is rule out the ridge along which the second exponential becomes redundant or merges with the first; here that takes a prior about as precise as normal(0, 0.5) on these unit-scale parameters, saying that both rates are of order 0.1 to 1.
"

# ╔═╡ dec52099-e699-454b-a7b6-d1a99999e8ba
md" ### Exercises 12.8-12.10: treatment error models."

# ╔═╡ 055c9955-4285-41db-8e0b-877e34f4693e
md"
Pre-test ``x_i = \delta_0 + \alpha_i + \gamma_{i0} + \epsilon_{i0}`` and post-test ``y_i = \delta_1 + \alpha_i + \theta z_i + \gamma_{i1} + \epsilon_{i1}``, with ``\alpha_i \sim \text{normal}(0, \sigma_\alpha)``, ``\epsilon \sim \text{normal}(0, \sigma_\epsilon)``, and for the controls ``\gamma_{i0} = \gamma_{i1}``. In the replacement model, ``\gamma_{i0}`` and ``\gamma_{i1}`` are independent ``\text{normal}(0, \sigma_\gamma)`` for the treated; in the additive model ``\gamma_{i0} \equiv 0``; in the subtractive model ``\gamma_{i1} \equiv 0``.

With two measurements per unit, the unit-level terms are best integrated out: ``(x_i, y_i)`` is bivariate normal with mean ``(\delta_0, \delta_1 + \theta z_i)`` and a covariance matrix that depends on the model and on ``z_i``:

| | control: var x, var y, cov | treated: var x, var y, cov |
|---|---|---|
| replacement | ``V_\alpha + V_\gamma + V_\epsilon``, same, ``V_\alpha + V_\gamma`` | ``V_\alpha + V_\gamma + V_\epsilon``, same, ``V_\alpha`` |
| additive | ``V_\alpha + V_\epsilon``, same, ``V_\alpha`` | ``V_\alpha + V_\epsilon``, ``V_\alpha + V_\gamma + V_\epsilon``, ``V_\alpha`` |
| subtractive | ``V_\alpha + V_\epsilon``, same, ``V_\alpha`` | ``V_\alpha + V_\gamma + V_\epsilon``, ``V_\alpha + V_\epsilon``, ``V_\alpha`` |

(In the additive and subtractive models, ``\gamma`` is zero at one time and equal at both times for controls, so it is zero for them.)
"

# ╔═╡ 2559f0f6-4bf8-4054-b692-cde41479210a
stan_treat_err = "
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
  array[N] int<lower=0, upper=1> z;
  int<lower=1, upper=3> type;   // 1 replacement, 2 additive, 3 subtractive
  real<lower=0> prior_scale;
}
parameters {
  real delta0;
  real delta1;
  real theta;
  real<lower=0> sigma_alpha;
  real<lower=0> sigma_gamma;
  real<lower=0> sigma_eps;
}
model {
  real Va = square(sigma_alpha);
  real Vg = square(sigma_gamma);
  real Ve = square(sigma_eps);
  matrix[2, 2] S0;
  matrix[2, 2] S1;
  if (type == 1) {
    S0 = [[Va + Vg + Ve, Va + Vg], [Va + Vg, Va + Vg + Ve]];
    S1 = [[Va + Vg + Ve, Va], [Va, Va + Vg + Ve]];
  } else if (type == 2) {
    S0 = [[Va + Ve, Va], [Va, Va + Ve]];
    S1 = [[Va + Ve, Va], [Va, Va + Vg + Ve]];
  } else {
    S0 = [[Va + Ve, Va], [Va, Va + Ve]];
    S1 = [[Va + Vg + Ve, Va], [Va, Va + Ve]];
  }
  delta0 ~ normal(75, 25);
  delta1 ~ normal(75, 25);
  theta ~ normal(0, 10);
  sigma_alpha ~ normal(0, prior_scale);
  sigma_gamma ~ normal(0, prior_scale);
  sigma_eps ~ normal(0, prior_scale);
  for (i in 1:N)
    [x[i], y[i]]' ~ multi_normal([delta0, delta1 + theta * z[i]]', z[i] == 1 ? S1 : S0);
}
";

# ╔═╡ a3f60310-7178-4db0-a203-e2e52dbc66a2
begin
	m_te = StanModel("treat_err", stan_treat_err)
	function simulate_te(type; n = 1000, δ0 = 70.0, δ1 = 72.0, θ = 5.0, σα = 8.0, σγ = 5.0, σϵ = 3.0, seed = 16)
		rng = Xoshiro(seed)
		z = Int.(rand(rng, n) .< 0.5)
		α = σα .* randn(rng, n)
		g0, g1 = zeros(n), zeros(n)
		for i in 1:n
			if type == :replacement
				g0[i] = σγ * randn(rng)
				g1[i] = z[i] == 1 ? σγ * randn(rng) : g0[i]
			elseif type == :additive
				g1[i] = z[i] == 1 ? σγ * randn(rng) : 0.0
			else
				g0[i] = z[i] == 1 ? σγ * randn(rng) : 0.0
			end
		end
		x = δ0 .+ α .+ g0 .+ σϵ .* randn(rng, n)
		y = δ1 .+ α .+ θ .* z .+ g1 .+ σϵ .* randn(rng, n)
		(N = n, x = x, y = y, z = z)
	end
	ols_theta(d) = (X = hcat(ones(d.N), d.x, d.z); b = X \ d.y; r = d.y - X * b;
		(estimate = b[3], se = sqrt(sum(abs2, r) / (d.N - 3) * inv(X' * X)[3, 3])))
	types = [:replacement, :additive, :subtractive]
end;

# ╔═╡ d6f636c4-bd06-4c71-a11c-bff63e078965
md" (12.8) Data simulated from each model (1000 students, true ``\theta = 5``), fit with the same model and with the regression of ``y`` on ``x`` and ``z``:"

# ╔═╡ e9c87b2f-8f5b-42c3-8605-fcbd08fd10b2
DataFrame(map(enumerate(types)) do (k, t)
	d = simulate_te(t)
	p = posterior_df(stan(m_te, Sample(); data = merge(d, (type = k, prior_scale = 20.0)), seed = 16))
	o = ols_theta(d)
	(model = t, theta_model = mean(p.theta), se_model = std(p.theta), sigma_gamma = mean(p.sigma_gamma),
	 theta_regression = o.estimate, se_regression = o.se)
end)

# ╔═╡ 51c670bf-d935-45b2-883c-1ae261d9e308
md"
The structured models and the simple regression give practically the same estimate and standard error for ``\theta`` (randomization makes the regression valid too); the estimates are within about one standard error of the true 5. The structured models also estimate how the treatment changes the variance and correlation (``\sigma_\gamma``, true value 5).

(12.9) With the unit-level terms integrated out, even 50 students give a stable fit; ``\sigma_\gamma`` is just uncertain, and a tighter half-normal(0, 10) prior changes little. The version with latent ``\alpha_i`` and ``\gamma_i`` as parameters would be much harder to fit with few students (it has the funnels of the measurement error model above):
"

# ╔═╡ 11136544-8aaa-4538-b3af-8f4f823e9887
DataFrame(map(Iterators.product([50, 200], [20.0, 10.0])) do (n, s)
	d = simulate_te(:replacement; n, seed = 17)
	fit = stan(m_te, Sample(); data = merge(d, (type = 1, prior_scale = s)), seed = 17)
	g = diagnostics(fit, ["theta", "sigma_gamma"])
	(n = n, prior_scale = s, theta = g.mean[1], theta_sd = g.sd[1], sigma_gamma = g.mean[2], sigma_gamma_sd = g.sd[2],
	 max_rhat = maximum(g.rhat), divergent = g.divergent[1])
end |> vec)

# ╔═╡ 0b984e3b-5bfa-4bee-838c-2ddaf036be87
md" (12.10) Data from the simple additive model ``y = 20 + 0.75 x + 5 z + \text{normal}(0, 4)``, fit with the three treatment error models:"

# ╔═╡ fca622c8-6225-4de1-8c0f-63138e622f72
let
	rng = Xoshiro(18)
	n = 1000
	z = Int.(rand(rng, n) .< 0.5)
	x = 70 .+ 9 .* randn(rng, n)
	y = 20 .+ 0.75 .* x .+ 5 .* z .+ 4 .* randn(rng, n)
	d = (N = n, x = x, y = y, z = z)
	o = ols_theta(d)
	DataFrame(vcat([(model = "regression (true model)", theta = o.estimate, se = o.se)],
		map(enumerate(types)) do (k, t)
			p = posterior_df(stan(m_te, Sample(); data = merge(d, (type = k, prior_scale = 20.0)), seed = 18))
			(model = string(t), theta = mean(p.theta), se = std(p.theta))
		end))
end

# ╔═╡ 5b0e090a-6070-466d-928a-d992af3148a4
md"
The treatment error models assume that ``x`` and ``y`` share the unit effect with coefficient 1, which is wrong here (``b = 0.75``); still, because of randomization, they give practically the same estimate of ``\theta`` as the true regression model, with standard errors about 10% larger.
"

# ╔═╡ Cell order:
# ╠═e431f555-e0b7-4b0d-8590-0021951d8210
# ╠═375bee5d-498f-4fc9-a13b-97ada8f13470
# ╠═a0ceeb47-329c-4719-b109-8854fcdfe305
# ╟─60484c29-8552-4a2c-bdd5-732baf2fa242
# ╟─b55f9555-2152-49d1-ab13-a23555d01529
# ╠═1b23b034-9ecb-465f-99b0-c6f91464f91c
# ╟─668c67f3-4c52-464b-b2ab-cfbcea90cf86
# ╠═445a6753-10cb-45b8-8bd2-167021049b13
# ╟─db596652-2f52-4c54-86a6-bbc556031910
# ╠═b995dd40-65b9-43c3-854e-3d538559ad88
# ╠═04bfbbb9-5e64-430c-8f00-05008e23e42e
# ╟─60ffc9ed-d271-4f0a-836b-6402f407c1d7
# ╠═7c8d98f0-e6b4-4dc4-84d8-564ec31973e8
# ╟─270c6242-9d53-4aa4-a1de-e296b2fcbfea
# ╠═4381be64-4425-4765-9a6e-2e943a76e963
# ╟─0169a5f0-e5b5-433d-b6f7-f742f8aaca29
# ╟─38f38ef7-b00a-4e63-bebe-25e46cc6a531
# ╠═1669adf0-20f3-43cb-8df0-b55504c18a8a
# ╟─0b2a2d65-69ae-4d3d-828f-50260d7614b0
# ╟─dec52099-e699-454b-a7b6-d1a99999e8ba
# ╟─055c9955-4285-41db-8e0b-877e34f4693e
# ╠═2559f0f6-4bf8-4054-b692-cde41479210a
# ╠═a3f60310-7178-4db0-a203-e2e52dbc66a2
# ╟─d6f636c4-bd06-4c71-a11c-bff63e078965
# ╠═e9c87b2f-8f5b-42c3-8605-fcbd08fd10b2
# ╟─51c670bf-d935-45b2-883c-1ae261d9e308
# ╠═11136544-8aaa-4538-b3af-8f4f823e9887
# ╟─0b984e3b-5bfa-4bee-838c-2ddaf036be87
# ╠═fca622c8-6225-4de1-8c0f-63138e622f72
# ╟─5b0e090a-6070-466d-928a-d992af3148a4
