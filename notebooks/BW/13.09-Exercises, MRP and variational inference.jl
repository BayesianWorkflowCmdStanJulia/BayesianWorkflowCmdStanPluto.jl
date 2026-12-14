### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 5a1c4e1b-a9ab-43b7-88a2-c362eac90be3
using Pkg

# ╔═╡ 43916e52-e789-4d8e-bfff-5f3a775bf7a4
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 12742149-834d-4194-8f34-ebe47de35031
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ cb8fb82b-3f01-4ccc-892f-599a7b99bc23
md" ## Chapter 13.7 - Approximate algorithms: exercises 13.3 and 13.5 to 13.7."

# ╔═╡ 3f4283eb-266f-4f8f-813c-08bf4d5655b5
md" ##### Set page layout for notebook."

# ╔═╡ 376f5840-94b1-49b0-90c8-55ebfd2f3654
notebook_layout()

# ╔═╡ 4f9b5a4c-1220-4e5e-aafa-3fe04b93fcc7
md"""
Exercise 13.3 (MRP with 5000 simulated respondents and ways to speed the computation) and exercises 13.5 to 13.7 (what mean-field variational inference gets right and wrong for a multivariate normal target). Exercise 7.3 (MRP with the poststratification table of Lopez-Martin, Phillips, and Gelman) was not done in the chapter 7 notebooks; here the population, the poststratification table and a state-level predictor are simulated.
"""

# ╔═╡ 30c0d95b-9b01-4b33-b54a-3108c7dbce73
md" ### Exercise 13.3: MRP and faster computation."

# ╔═╡ 65e95559-53ea-4f2b-a854-2163c63c823f
md"
A simulated population: 50 states with a state-level predictor ``z_s`` (think: previous vote share), and in each state 4 age groups × 4 ethnic groups × 2 sexes = 32 cells with random population sizes. The outcome probability depends on all of them; the survey oversamples some groups, so the raw state means are biased.
"

# ╔═╡ cf586b04-6faa-4732-8675-2923558ee8b5
begin
	rng3 = Xoshiro(1303)
	S, A, E = 50, 4, 4
	z_state = rand(rng3, S) .- 0.5
	a_state_true = 1.5 .* z_state .+ 0.3 .* randn(rng3, S)
	a_age_true = [-0.4, -0.1, 0.1, 0.4]
	a_eth_true = [0.0, -0.8, 0.5, -0.3]
	b_male_true = -0.2
	cells = DataFrame([(state = s, age = a, eth = e, male = m) for s in 1:S for a in 1:A for e in 1:E for m in 0:1])
	eth_share = [0.6, 0.15, 0.15, 0.1]
	cells.N = [round(Int, rand(rng3, Gamma(2, 500)) * eth_share[r.eth] * 4 * (0.5 + rand(rng3))) + 1 for r in eachrow(cells)]
	cells.p_true = logistic.(-0.2 .+ a_state_true[cells.state] .+ a_age_true[cells.age] .+ a_eth_true[cells.eth] .+ b_male_true .* cells.male)
	truth = combine(groupby(cells, :state), [:N, :p_true] => ((n, p) -> sum(n .* p) / sum(n)) => :truth).truth
	# survey: selection probability higher for older people and for ethnic group 1
	sel = cells.N .* [0.5, 0.8, 1.2, 1.6][cells.age] .* [1.5, 0.6, 0.6, 0.6][cells.eth]
	resp = rand(rng3, Distributions.Categorical(sel ./ sum(sel)), 5000)
	survey = cells[resp, [:state, :age, :eth, :male]]
	survey.y = Int.(rand(rng3, 5000) .< cells.p_true[resp])
	nrow(survey)
end

# ╔═╡ 4e4b9300-beb5-491f-9a1f-ffe1622dbc17
stan_mrp = "
data {
  int<lower=0> N;
  int<lower=1> S;
  int<lower=1> A;
  int<lower=1> E;
  array[N] int<lower=1, upper=S> state;
  array[N] int<lower=1, upper=A> age;
  array[N] int<lower=1, upper=E> eth;
  vector[N] male;
  array[N] int<lower=0, upper=1> y;
  vector[S] z;
  int<lower=0, upper=1> fix_sigma;
  vector<lower=0>[3] sigma_fixed;
  // poststratification table
  int<lower=0> P;
  array[P] int<lower=1, upper=S> p_state;
  array[P] int<lower=1, upper=A> p_age;
  array[P] int<lower=1, upper=E> p_eth;
  vector[P] p_male;
  vector[P] p_N;
}
parameters {
  real alpha;
  real b_z;
  real b_male;
  array[fix_sigma ? 0 : 1] vector<lower=0>[3] sigma_par;
  vector[S] eta_state;
  vector[A] eta_age;
  vector[E] eta_eth;
}
transformed parameters {
  vector[3] sigma = fix_sigma ? sigma_fixed : sigma_par[1];
  vector[S] a_state = b_z * z + sigma[1] * eta_state;
  vector[A] a_age = sigma[2] * eta_age;
  vector[E] a_eth = sigma[3] * eta_eth;
}
model {
  alpha ~ normal(0, 2);
  b_z ~ normal(0, 2);
  b_male ~ normal(0, 1);
  if (!fix_sigma) sigma_par[1] ~ normal(0, 1);
  eta_state ~ std_normal();
  eta_age ~ std_normal();
  eta_eth ~ std_normal();
  y ~ bernoulli_logit(alpha + a_state[state] + a_age[age] + a_eth[eth] + b_male * male);
}
generated quantities {
  vector[S] theta_state;
  {
    vector[P] p = inv_logit(alpha + a_state[p_state] + a_age[p_age] + a_eth[p_eth] + b_male * p_male);
    vector[S] num = rep_vector(0, S);
    vector[S] den = rep_vector(0, S);
    for (i in 1:P) {
      num[p_state[i]] += p_N[i] * p[i];
      den[p_state[i]] += p_N[i];
    }
    theta_state = num ./ den;
  }
}
";

# ╔═╡ a528cecb-65f9-4693-a72f-5f9a913e331a
begin
	m_mrp = StanModel("mrp_13", stan_mrp)
	mrp_data(rows; fix_sigma = 0, sigma_fixed = [1.0, 1.0, 1.0]) = (N = length(rows), S = S, A = A, E = E,
		state = survey.state[rows], age = survey.age[rows], eth = survey.eth[rows], male = Float64.(survey.male[rows]), y = survey.y[rows],
		z = z_state, fix_sigma = fix_sigma, sigma_fixed = sigma_fixed,
		P = nrow(cells), p_state = cells.state, p_age = cells.age, p_eth = cells.eth, p_male = Float64.(cells.male), p_N = Float64.(cells.N))
	state_draws(fit) = Matrix(posterior_df(fit)[:, ["theta_state.$s" for s in 1:S]])
	t_brute = @elapsed fit_brute = stan(m_mrp, Sample(); data = mrp_data(1:5000), seed = 31)
	est_brute = state_draws(fit_brute)
end;

# ╔═╡ 8eea9b6b-ee16-47aa-87fe-70c02e2766d3
md"
(a) MRP estimates (posterior mean and 90% interval) and raw survey means against the true state values:
"

# ╔═╡ 3f31eb25-06a2-4e0b-8635-40553c451088
begin
	mrp_mean = vec(mean(est_brute; dims = 1))
	lo = [quantile(est_brute[:, s], 0.05) for s in 1:S]; hi = [quantile(est_brute[:, s], 0.95) for s in 1:S]
	raw = [mean(survey.y[survey.state .== s]) for s in 1:S]
	n_state = [count(==(s), survey.state) for s in 1:S]
	(rmse_mrp = sqrt(mean((mrp_mean .- truth) .^ 2)), rmse_raw = sqrt(mean((raw .- truth) .^ 2)),
	 coverage_90 = mean(lo .< truth .< hi), seconds = t_brute, divergent = sum(sampler_diagnostics(fit_brute).divergent))
end

# ╔═╡ f72fd287-2862-4042-bd55-aaf88135fe29
let
	f = Figure(; size = (1000, 420))
	ax = Axis(f[1, 1]; xlabel = "true state value", ylabel = "estimate")
	ablines!(ax, 0, 1; color = :grey)
	scatter!(ax, truth, raw; color = (:orange, 0.8), label = "raw survey mean")
	rangebars!(ax, truth, lo, hi; color = (:steelblue, 0.5))
	scatter!(ax, truth, mrp_mean; color = :steelblue, label = "MRP (90% interval)")
	axislegend(ax; position = :lt)
	ax2 = Axis(f[1, 2]; xlabel = "respondents in state", ylabel = "MRP estimate − truth")
	hlines!(ax2, 0; color = :grey)
	rangebars!(ax2, n_state, lo .- truth, hi .- truth; color = (:steelblue, 0.5))
	scatter!(ax2, n_state, mrp_mean .- truth; color = :steelblue)
	f
end

# ╔═╡ 2093f741-df61-4e3d-96ad-7a48e2fdf876
md"
(b) Three ways to speed the computation, compared with the brute-force run in time and in distance from the brute-force estimates and from the truth:
* five subsets of 1000 respondents, each fit separately, with the state estimates combined by precision weighting on the logit scale;
* 100 warmup and 100 sampling iterations per chain;
* the group-level scales fixed at their brute-force posterior medians.
"

# ╔═╡ cc6be188-91e6-43e7-b1ce-9dc61c0f2b54
begin
	logit(p) = log(p / (1 - p))
	t_sub = @elapsed subs = [state_draws(stan(m_mrp, Sample(); data = mrp_data(k:5:5000), seed = 31 + k)) for k in 1:5]
	sub_m = [vec(mean(logit.(d); dims = 1)) for d in subs]
	sub_v = [vec(var(logit.(d); dims = 1)) for d in subs]
	prec = sum(1 ./ v for v in sub_v)
	est_sub = logistic.(sum(m ./ v for (m, v) in zip(sub_m, sub_v)) ./ prec)
	t_short = @elapsed est_short = state_draws(stan(m_mrp, Sample(; num_warmup = 100, num_samples = 100); data = mrp_data(1:5000), seed = 32))
	sig_med = [median(posterior_df(fit_brute)[:, "sigma.$i"]) for i in 1:3]
	t_fixed = @elapsed est_fixed = state_draws(stan(m_mrp, Sample(); data = mrp_data(1:5000; fix_sigma = 1, sigma_fixed = sig_med), seed = 33))
	cmp(est) = (rmse_vs_truth = sqrt(mean((est .- truth) .^ 2)), max_diff_vs_brute_force = maximum(abs.(est .- mrp_mean)))
	DataFrame([(method = "brute force (1000 + 1000)", seconds = t_brute, cmp(mrp_mean)...),
		(method = "5 subsets combined", seconds = t_sub, cmp(est_sub)...),
		(method = "100 warmup + 100 draws", seconds = t_short, cmp(vec(mean(est_short; dims = 1)))...),
		(method = "group-level scales fixed", seconds = t_fixed, cmp(vec(mean(est_fixed; dims = 1)))...)])
end

# ╔═╡ d478327c-19cf-4749-a694-dbfff5041b71
md"
The short run (about 7 times faster) and the fixed scales (about 1.5 times faster) give practically the brute-force answer, and their errors against the truth are the same. The subset approach does worst: each subset has only about 20 respondents per state, so its group-level scales are poorly estimated, and the precision-weighted combination of the five posteriors counts the prior (the state-level regression) five times. Its estimates differ from the brute-force ones by up to 6 percentage points. Its time is for the five fits one after the other; run in parallel, they would take about a fifth of it.
"

# ╔═╡ c0e51ad7-56f1-4bf8-94eb-1122fc29e789
md" ### Exercises 13.5 and 13.6: mean-field VI for a multivariate normal."

# ╔═╡ 3c14d2e5-99a0-40d3-bc9b-3ac477592039
md"
**13.5** (a) By Jensen's inequality, ``-\text{KL}(q||p) = E_q \log(p/q) \le \log E_q(p/q) = \log 1 = 0``, with equality only if ``p/q`` is constant ``q``-almost everywhere, that is ``p = q``.

(b) ``\text{KL}(q||p) = E_q \log q - E_q \log p``. With ``q = \text{MVN}(\nu, \Psi)``, ``E_q \log q = -\frac{d}{2}\log(2\pi e) - \frac{1}{2}\log|\Psi|``, and ``-E_q \log p = \frac{d}{2}\log 2\pi + \frac{1}{2}\log|\Sigma| + \frac{1}{2}\left[(\nu - \mu)^T\Sigma^{-1}(\nu - \mu) + \text{tr}(\Sigma^{-1}\Psi)\right]``. For diagonal ``\Psi``, ``\text{tr}(\Sigma^{-1}\Psi) = \sum_i (\Sigma^{-1})_{ii}\Psi_{ii}``, which gives (13.3) with ``K = \frac{1}{2}(\log|\Sigma| - d)``.

(c) The quadratic term is minimized at ``\nu = \mu``; the derivative with respect to ``\Psi_{ii}`` is ``-\frac{1}{2\Psi_{ii}} + \frac{1}{2}(\Sigma^{-1})_{ii} = 0``, so ``\Psi_{ii} = 1/(\Sigma^{-1})_{ii}``.

(d) The conditional variance of ``z_i`` given the others in a multivariate normal is the inverse of the ``i``-th diagonal element of the precision matrix (by the block inverse, it is the Schur complement ``\Sigma_{ii} - \Sigma_{i,-i}\Sigma_{-i,-i}^{-1}\Sigma_{-i,i}``, and ``(\Sigma^{-1})_{ii}`` is its inverse).

(e) The conditional variance is at most the marginal variance, ``\Psi_{ii} = \text{var}(z_i | z_{-i}) \le \Sigma_{ii}``, with equality only if ``\Sigma_{i,-i} = 0``. A non-diagonal ``\Sigma`` has a nonzero ``\Sigma_{ij}``, ``i \ne j``, so the inequality is strict for both ``i`` and ``j``.

**13.6** (a) ``H(p) = \frac{1}{2}\log\left((2\pi e)^d |\Sigma|\right)``. (The book's formula, ``\log |\Sigma| (2\pi e)^{d/2}``, misses the square root on ``|\Sigma|``.)

(b) At the optimum, ``\nu = \mu`` and ``\sum_i(\Sigma^{-1})_{ii}\Psi_{ii} = d``, so (13.3) with the constant gives ``\text{KL} = \frac{1}{2}(\log|\Sigma| - \log|\Psi|) = H(p) - H(q)``.

(c) Since KL ≥ 0, ``H(q) \le H(p)``: the variational approximation underestimates the entropy, strictly unless ``\Sigma`` is diagonal.

A numerical check with a random 10-dimensional covariance matrix:
"

# ╔═╡ f827107a-d2ca-45d6-b3e0-da158bf61339
begin
	rng5 = Xoshiro(135)
	d5 = 10
	Lr = randn(rng5, d5, d5)
	Σ5 = Lr * Lr' ./ d5 + 0.1I
	Λ5 = inv(Σ5)
	Ψopt = 1 ./ diag(Λ5)
	entropy_mvn(Σ) = 0.5 * (size(Σ, 1) * log(2π * ℯ) + logdet(Σ))
	kl(ψ) = 0.5 * (sum(diag(Λ5) .* ψ) - d5 + logdet(Σ5) - sum(log.(ψ)))
	# KL at the optimum, and after random perturbations of the optimum
	perturbed = minimum(kl(Ψopt .* exp.(0.1 .* randn(rng5, d5))) for _ in 1:1000)
	(kl_at_optimum = kl(Ψopt), H_p_minus_H_q = entropy_mvn(Σ5) - entropy_mvn(Diagonal(Ψopt)), smallest_kl_perturbed = perturbed,
	 all_Psi_below_Sigma = all(Ψopt .< diag(Σ5)))
end

# ╔═╡ 300901aa-6557-4161-8ffc-5d4b657cc15f
md" ### Exercise 13.7: ADVI on a 10-dimensional normal."

# ╔═╡ 6f5c95a1-a564-4ee6-a041-77a3ffeecf4d
stan_mvn10 = "
data {
  int<lower=1> d;
  vector[d] mu;
  cov_matrix[d] Sigma;
}
parameters {
  vector[d] z;
}
model {
  z ~ multi_normal(mu, Sigma);
}
";

# ╔═╡ 82a7516d-f685-4af5-a5c2-6499a1443965
begin
	advi = DataFrame(stan(StanModel("mvn10", stan_mvn10),
		Variational(; algorithm = :meanfield, iter = 50_000, tol_rel_obj = 1e-4, output_samples = 20_000);
		data = (d = d5, mu = zeros(d5), Sigma = Σ5), seed = 16))
	Zq = Matrix(advi[:, ["z.$i" for i in 1:d5]])
	var_advi = vec(var(Zq; dims = 1))
	DataFrame(coordinate = 1:d5, Sigma_ii = diag(Σ5), conditional_var = Ψopt, advi_var = var_advi, advi_mean = vec(mean(Zq; dims = 1)))
end

# ╔═╡ bc3ddc10-772b-4be5-82df-9ff901fed9c1
(entropy_p = entropy_mvn(Σ5), entropy_optimal_q = entropy_mvn(Diagonal(Ψopt)), entropy_advi = entropy_mvn(Diagonal(var_advi)))

# ╔═╡ 0e751908-b841-4eb6-8454-0d9a7783da4b
let
	f = Figure(; size = (700, 380))
	ax = Axis(f[1, 1]; xlabel = "coordinate", ylabel = "variance", xticks = 1:d5)
	scatter!(ax, 1:d5, diag(Σ5); color = :black, markersize = 12, label = "marginal variance Σᵢᵢ")
	scatter!(ax, 1:d5, Ψopt; color = :red, marker = :diamond, markersize = 12, label = "1 / (Σ⁻¹)ᵢᵢ")
	scatter!(ax, 1:d5, var_advi; color = :steelblue, marker = :xcross, markersize = 12, label = "ADVI mean-field")
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ d2f1f6f9-c55a-4cd9-a371-7ee57d372a6b
md"
ADVI's stochastic optimization lands near the theoretical optimum: its variances are 5% to 20% above the conditional variances ``1/(\Sigma^{-1})_{ii}`` (the optimization is noisy and stops early) but far below the marginal variances ``\Sigma_{ii}``, by a factor of 2 to 6. The entropy is underestimated too: 10.5 against the true 12.7 (the optimal ``q`` has 9.8).
"

# ╔═╡ Cell order:
# ╠═5a1c4e1b-a9ab-43b7-88a2-c362eac90be3
# ╠═43916e52-e789-4d8e-bfff-5f3a775bf7a4
# ╠═12742149-834d-4194-8f34-ebe47de35031
# ╟─cb8fb82b-3f01-4ccc-892f-599a7b99bc23
# ╟─3f4283eb-266f-4f8f-813c-08bf4d5655b5
# ╠═376f5840-94b1-49b0-90c8-55ebfd2f3654
# ╟─4f9b5a4c-1220-4e5e-aafa-3fe04b93fcc7
# ╟─30c0d95b-9b01-4b33-b54a-3108c7dbce73
# ╟─65e95559-53ea-4f2b-a854-2163c63c823f
# ╠═cf586b04-6faa-4732-8675-2923558ee8b5
# ╠═4e4b9300-beb5-491f-9a1f-ffe1622dbc17
# ╠═a528cecb-65f9-4693-a72f-5f9a913e331a
# ╟─8eea9b6b-ee16-47aa-87fe-70c02e2766d3
# ╠═3f31eb25-06a2-4e0b-8635-40553c451088
# ╠═f72fd287-2862-4042-bd55-aaf88135fe29
# ╟─2093f741-df61-4e3d-96ad-7a48e2fdf876
# ╠═cc6be188-91e6-43e7-b1ce-9dc61c0f2b54
# ╟─d478327c-19cf-4749-a694-dbfff5041b71
# ╟─c0e51ad7-56f1-4bf8-94eb-1122fc29e789
# ╟─3c14d2e5-99a0-40d3-bc9b-3ac477592039
# ╠═f827107a-d2ca-45d6-b3e0-da158bf61339
# ╟─300901aa-6557-4161-8ffc-5d4b657cc15f
# ╠═6f5c95a1-a564-4ee6-a041-77a3ffeecf4d
# ╠═82a7516d-f685-4af5-a5c2-6499a1443965
# ╠═bc3ddc10-772b-4be5-82df-9ff901fed9c1
# ╠═0e751908-b841-4eb6-8454-0d9a7783da4b
# ╟─d2f1f6f9-c55a-4cd9-a371-7ee57d372a6b
