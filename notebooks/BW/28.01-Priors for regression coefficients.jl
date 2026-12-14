### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ de03035d-7d26-47c8-a6aa-97ca28d3cfb1
using Pkg

# ╔═╡ f7a0a283-4cda-473d-a588-949bb4ead335
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 872943b4-b245-42ce-95fc-72a0024cdb4f
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 0aed8849-1ae4-4302-a896-ab97b3ee0588
md" ## Chapter 28.1-28.2 - Models for regression coefficients and variable selection, student grades: priors for regression coefficients."

# ╔═╡ 6d6d64bb-8135-4f75-9240-e9bcffd20a26
md" ##### Set page layout for notebook."

# ╔═╡ e849d8c7-9239-4bf6-9d75-817fb59d26fc
notebook_layout()

# ╔═╡ 5149f850-e6ad-475e-a0d5-561bf8d4e29a
md"""
Predicting the median exam grades in mathematics (382 students) and Portuguese (657 students) from 26 predictors. With many predictors the prior on the coefficients matters: a flat or wide normal prior favors overfitting, while scaled normal, regularized horseshoe and R2D2 priors keep the implied prior on ``R^2`` reasonable.
"""

# ╔═╡ ba594157-098c-4f92-af62-5f6141c67e77
begin
	predictors = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "traveltime",
		"studytime", "failures", "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet",
		"romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences"]
	student = CSV.read(bw_datadir("student", "student-merged-all.csv"), DataFrame; missingstring = "NA")
	# median of the (up to 3) exam grades of a subject, a grade of 0 means the exam was not taken;
	# students with a missing predictor are dropped; the predictors are standardized
	function grades(subject)
		G = Matrix{Union{Missing, Float64}}(student[:, ["G$(k)$subject" for k in 1:3]])
		G[coalesce.(G .== 0, false)] .= missing
		g = [all(ismissing, r) ? NaN : median(skipmissing(r)) for r in eachrow(G)]
		keep = isfinite.(g) .& [all(!ismissing, r) for r in eachrow(student[:, predictors])]
		X = Float64.(Matrix(student[keep, predictors]))
		(y = g[keep], X = (X .- mean(X; dims = 1)) ./ std(X; dims = 1))
	end
	mat = grades("mat")
	por = grades("por")
	(n_math = length(mat.y), n_portuguese = length(por.y), sd_math = std(mat.y), sd_portuguese = std(por.y))
end

# ╔═╡ 8cd41d77-4712-4e83-ab9e-b485e0c84315
let
	f = Figure(; size = (900, 300))
	for (i, (d, l)) in enumerate([(mat, "Median math exam score"), (por, "Median Portuguese exam score")])
		ax = Axis(f[1, i]; xlabel = l, yticksvisible = false, yticklabelsvisible = false)
		c = countmap(d.y); barplot!(ax, collect(keys(c)), collect(values(c)); width = 0.45, color = :steelblue)
	end
	f
end

# ╔═╡ 38a7c061-98d6-40bb-b0cf-68ab3e71b0a7
md"
Figure 28.1: the distributions of the median exam scores. Each student had 1 to 3 exam scores in each subject.

As in the book's code, all predictors, also the binary ones, are standardized to standard deviation 1.
"

# ╔═╡ ae25d4fc-7f77-4e91-8eab-d33b53992c1e
md" ### 28.2 Models for regression coefficients."

# ╔═╡ 42e66c65-dcf8-437b-982f-c53151058ef2
md"
The coefficients get a flat prior (`scale_b = 0`), or independent normal priors with scale `scale_b`, in the first Stan program; the intercept and residual scale get brms' default Student-t priors.
"

# ╔═╡ c6d867b7-148c-4488-9924-1dd7c98470de
stan_normal = "
// linear regression with independent normal(0, scale_b) priors on the coefficients
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;          // standardized predictors
  vector[N] y;
  real<lower=0> scale_b;   // 0 means a flat prior
  real loc_alpha;
  real<lower=0> scale_alpha;
  real<lower=0> scale_sigma;
}
parameters {
  real alpha;
  vector[K] b;
  real<lower=0> sigma;
}
model {
  alpha ~ student_t(3, loc_alpha, scale_alpha);
  if (scale_b > 0) b ~ normal(0, scale_b);
  sigma ~ student_t(3, 0, scale_sigma);
  y ~ normal_id_glm(X, alpha, b, sigma);
}
generated quantities {
  vector[N] log_lik;
  real R2;
  {
    vector[N] mu = alpha + X * b;
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | mu[n], sigma);
    R2 = variance(mu) / (variance(mu) + square(sigma));
  }
}
";

# ╔═╡ 4be02848-fb77-43d5-9b8f-f03244504d6c
# data for the Stan programs, with brms' default priors for the intercept and the residual scale
standata(d; kw...) = (N = length(d.y), K = size(d.X, 2), X = d.X, y = d.y, loc_alpha = median(d.y),
	scale_alpha = max(2.5, mad(d.y; normalize = true)), scale_sigma = max(2.5, mad(d.y; normalize = true)), kw...);

# ╔═╡ ef66f576-ff66-40ff-96a5-dab210d91adc
# LOO-R2 as in brms' loo_R2: PSIS-LOO means of the linear predictor and Bayesian bootstrap draws
function loo_R2(mu, ll, y; nb = 4000, rng = Xoshiro(1))
	w, _ = psis_weights(ll)
	e = y .- vec(sum(w .* mu; dims = 1))
	map(1:nb) do _
		a = -log.(rand(rng, length(y))); a ./= sum(a)
		vw(v) = sum(a .* (v .- sum(a .* v)) .^ 2)
		1 - vw(e) / vw(y)
	end
end;

# ╔═╡ 6f73c62d-bfdd-4830-8528-4de2c75fc24a
begin
	fit_flat = stan(StanModel("student_normal", stan_normal), Sample(); data = standata(mat; scale_b = 0.0), seed = 1)
	post_flat = DataFrame(fit_flat)
	mu_of(post, X) = post.alpha .+ Matrix(post[:, ["b.$k" for k in 1:size(X, 2)]]) * X'
	ll_of(post) = Matrix(post[:, r"^log_lik\."])
	r2_flat = loo_R2(mu_of(post_flat, mat.X), ll_of(post_flat), mat.y)
	(bayes_R2 = round(mean(post_flat.R2); digits = 2), loo_R2 = round(mean(r2_flat); digits = 2))
end

# ╔═╡ e4ce06c1-3598-42c4-af9c-823c7c900f0d
md"
Book: Bayesian ``R^2`` 0.32 and LOO-``R^2`` 0.19. Here both are lower, but the difference that shows the overfitting is similar. (With the data file of the book's repository, the least squares fit has LOO-``R^2`` 0.14 as well.)
"

# ╔═╡ 0323d5b5-af28-4659-91db-5d173a302912
# marginal posteriors as densities scaled to the same height, as bayesplot's mcmc_areas (98% outer range)
function areas!(ax, draws::AbstractMatrix, names; prob = 0.5, prob_outer = 0.98)
	n = length(names)
	for (j, v) in enumerate(eachcol(draws))
		lo, hi = quantile(v, [(1 - prob_outer) / 2, (1 + prob_outer) / 2])
		k = kde(v)
		x = range(lo, hi; length = 200); dens = pdf(k, x); dens ./= maximum(dens) / 0.9
		base = n - j + 1
		band!(ax, x, fill(base, length(x)), base .+ dens; color = (:lightblue, 0.6))
		lines!(ax, x, base .+ dens; color = :steelblue)
		mi = median(v); lines!(ax, [mi, mi], [base, base + pdf(k, mi) / (maximum(pdf(k, x)) / 0.9)]; color = :darkblue)
	end
	vlines!(ax, [0]; color = :grey, linestyle = :dash)
	ax.yticks = (n:-1:1, names)
	ax
end;

# ╔═╡ 10e4af0a-8f9a-475c-97a5-8876f2bb992e
let
	f = Figure(; size = (700, 650))
	ax = Axis(f[1, 1]; xlabel = "Coefficient")
	areas!(ax, Matrix(post_flat[:, ["b.$k" for k in 1:26]]), predictors)
	xlims!(ax, -1.5, 1.5)
	f
end

# ╔═╡ 78eaebbb-32ed-4ea3-b072-ee6a3f17afa0
md"
Figure 28.2: marginal posteriors of the coefficients with a flat prior, for the median math exam scores.
"

# ╔═╡ bafd14ae-251c-4c26-9b21-429e78a3f81a
md"
#### Implied priors on ``R^2``

The four priors: wide normal(0, 2.5); scaled normal with standard deviation ``\sqrt{0.3/26}\,\text{sd}(y)``; the regularized horseshoe with a prior guess of 6 relevant coefficients; and R2D2 with a beta(1, 2) prior on ``R^2`` (mean 1/3, precision 3) and concentration 1/2.
"

# ╔═╡ b4422397-f839-4500-9ea1-7f29f4b13459
stan_rhs = "
// linear regression with the regularized horseshoe prior (as brms' horseshoe(), df 1, slab df 4)
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;
  real<lower=0> scale_global;  // multiplied by sigma
  real<lower=0> scale_slab;
  real loc_alpha;
  real<lower=0> scale_alpha;
  real<lower=0> scale_sigma;
}
parameters {
  real alpha;
  vector[K] z;
  vector<lower=0>[K] lambda;
  real<lower=0> tau;
  real<lower=0> c2_aux;
  real<lower=0> sigma;
}
transformed parameters {
  vector[K] b;
  {
    real c2 = square(scale_slab) * c2_aux;
    vector[K] lambda_tilde = sqrt(c2 * square(lambda) ./ (c2 + square(tau) * square(lambda)));
    b = z .* lambda_tilde * tau;
  }
}
model {
  alpha ~ student_t(3, loc_alpha, scale_alpha);
  z ~ std_normal();
  lambda ~ student_t(1, 0, 1);
  tau ~ student_t(1, 0, scale_global * sigma);
  c2_aux ~ inv_gamma(2, 2);
  sigma ~ student_t(3, 0, scale_sigma);
  y ~ normal_id_glm(X, alpha, b, sigma);
}
generated quantities {
  vector[N] log_lik;
  real R2;
  {
    vector[N] mu = alpha + X * b;
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | mu[n], sigma);
    R2 = variance(mu) / (variance(mu) + square(sigma));
  }
}
";

# ╔═╡ 05b5fb8a-0374-4388-8485-62aa9c102456
stan_r2d2 = "
// linear regression with the R2D2 prior (as brms' R2D2(), for standardized predictors)
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;
  real<lower=0, upper=1> mean_R2;
  real<lower=0> prec_R2;
  real<lower=0> cons_D2;
  real loc_alpha;
  real<lower=0> scale_alpha;
  real<lower=0> scale_sigma;
}
parameters {
  real alpha;
  vector[K] z;
  real<lower=0, upper=1> R2_prior;   // the R2 of the prior, R2 / (1 - R2) = tau2 / sigma2
  simplex[K] phi;
  real<lower=0> sigma;
}
transformed parameters {
  vector[K] b = z .* sqrt(phi * R2_prior / (1 - R2_prior)) * sigma;
}
model {
  alpha ~ student_t(3, loc_alpha, scale_alpha);
  z ~ std_normal();
  R2_prior ~ beta(mean_R2 * prec_R2, (1 - mean_R2) * prec_R2);
  phi ~ dirichlet(rep_vector(cons_D2, K));
  sigma ~ student_t(3, 0, scale_sigma);
  y ~ normal_id_glm(X, alpha, b, sigma);
}
generated quantities {
  vector[N] log_lik;
  real R2;
  {
    vector[N] mu = alpha + X * b;
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | mu[n], sigma);
    R2 = variance(mu) / (variance(mu) + square(sigma));
  }
}
";

# ╔═╡ 22a42f6d-04cb-4dfe-8359-2d52800c9063
r2d2_prior = (mean_R2 = 1 / 3, prec_R2 = 3.0, cons_D2 = 0.5);

# ╔═╡ ee3cacbc-807e-474e-a3ce-85d475fb0123
begin
	p0 = 6
	n_mat, K = size(mat.X)
	prior_data = Dict(
		"Wide normal" => (scale_b = 2.5,),
		"Scaled normal" => (scale_b = sqrt(0.3 / K) * std(mat.y),),
		"Horseshoe" => (scale_global = p0 / (K - p0) / sqrt(n_mat), scale_slab = std(mat.y) / sqrt(p0) * sqrt(0.3)),
		"R2D2" => r2d2_prior)
	prior_names = ["Wide normal", "Scaled normal", "Horseshoe", "R2D2"]
end;

# ╔═╡ e6e61470-da69-44db-928d-010f8ba40512
md"
The book samples the priors with brms (`sample_prior = \"only\"`). Here the implied prior on ``R^2`` is computed with independent draws from the priors, for the same predictors:
"

# ╔═╡ 49727667-8c86-4db4-8984-c73cfb7a392f
# R2 of draws from the priors of the coefficients and the residual scale
function prior_R2(name, X; ndraws = 20_000, rng = Xoshiro(1))
	N, K = size(X)
	s0 = standata(mat).scale_sigma
	map(1:ndraws) do _
		sigma = abs(rand(rng, TDist(3))) * s0
		z = randn(rng, K)
		b = if name == "Wide normal" || name == "Scaled normal"
			prior_data[name].scale_b .* z
		elseif name == "Horseshoe"
			pd = prior_data[name]
			lambda = abs.(rand(rng, Cauchy(), K)); tau = abs(rand(rng, Cauchy())) * pd.scale_global * sigma
			c2 = pd.scale_slab^2 * rand(rng, InverseGamma(2, 2))
			z .* sqrt.(c2 .* lambda .^ 2 ./ (c2 .+ tau^2 .* lambda .^ 2)) .* tau
		else
			R2 = rand(rng, Beta(r2d2_prior.mean_R2 * r2d2_prior.prec_R2, (1 - r2d2_prior.mean_R2) * r2d2_prior.prec_R2))
			phi = rand(rng, Dirichlet(K, r2d2_prior.cons_D2))
			z .* sqrt.(phi .* R2 ./ (1 - R2)) .* sigma
		end
		v = var(X * b)
		v / (v + sigma^2)
	end
end;

# ╔═╡ d084b9b9-7cfc-4581-b1de-9410dde93156
begin
	fits_prior = Dict(
		"Wide normal" => stan(StanModel("student_normal", stan_normal), Sample();
			data = standata(mat; prior_data["Wide normal"]...), seed = 1),
		"Scaled normal" => stan(StanModel("student_normal", stan_normal), Sample();
			data = standata(mat; prior_data["Scaled normal"]...), seed = 1),
		"Horseshoe" => stan(StanModel("student_rhs", stan_rhs), Sample(; delta = 0.95);
			data = standata(mat; prior_data["Horseshoe"]...), seed = 1),
		"R2D2" => stan(StanModel("student_r2d2", stan_r2d2), Sample(); data = standata(mat; r2d2_prior...), seed = 1))
	posts_prior = Dict(n => DataFrame(f) for (n, f) in fits_prior)
	R2_prior = Dict(n => prior_R2(n, mat.X) for n in prior_names)
	R2_loo = Dict(n => loo_R2(mu_of(p, mat.X), ll_of(p), mat.y) for (n, p) in posts_prior)
	DataFrame(prior = prior_names,
		prior_R2_median = [round(median(R2_prior[n]); digits = 2) for n in prior_names],
		bayes_R2 = [round(mean(posts_prior[n].R2); digits = 2) for n in prior_names],
		loo_R2 = [round(mean(R2_loo[n]); digits = 2) for n in prior_names],
		loo_R2_90 = [round.(quantile(R2_loo[n], [0.05, 0.95]); digits = 2) for n in prior_names],
		divergent = [sum(sampler_diagnostics(fits_prior[n]).divergent) for n in prior_names])
end

# ╔═╡ a4c9fae3-6643-45cb-afb2-9d28a3d3a5f0
md"
The regularized horseshoe is sampled with `adapt_delta = 0.95`; with the default 0.8 there were a few divergent transitions.
"

# ╔═╡ b88cf417-b06c-4330-a9ea-18f03a4fec2a
let
	f = Figure(; size = (1000, 600))
	styles = Dict("Wide normal" => :solid, "Scaled normal" => :dash, "Horseshoe" => :dot, "R2D2" => :dashdot)
	panels = [("a) Implied prior on R²", R2_prior, (0, 1)), ("b) Implied prior on R²", R2_prior, (0, 0.5)),
		("c) Posterior R²", Dict(n => posts_prior[n].R2 for n in prior_names), (0, 0.5)), ("d) LOO-R²", R2_loo, (0, 0.5))]
	for (i, (t, D, lim)) in enumerate(panels)
		ax = Axis(f[(i - 1) ÷ 2 + 1, (i - 1) % 2 + 1]; title = t, xlabel = "R²", yticksvisible = false, yticklabelsvisible = false)
		for n in prior_names
			v = D[n]
			k = kde(v; boundary = (min(minimum(v), 0.0) - 0.01, max(maximum(v), 1.0) + 0.01))
			x = range(lim...; length = 300)
			lines!(ax, x, pdf(k, x); linestyle = styles[n], color = :black, label = n)
		end
		xlims!(ax, lim...)
		i == 1 && axislegend(ax; position = :ct)
	end
	f
end

# ╔═╡ 8c8e9551-5123-4647-a538-6a66b5e03e70
md"
Figure 28.3: (a) the implied priors on ``R^2``, (b) a section of them, (c) the posterior and (d) the LOO-``R^2`` distributions. The wide normal prior strongly favors ``R^2`` near 1 and pushes the posterior toward higher values (overfitting); the other three priors slightly favor smaller values.
"

# ╔═╡ 5e364250-0d85-4811-a5e1-b41f75cbe107
begin
	loos_prior = Dict(n => psisloo(ll_of(posts_prior[n]))[2] for n in prior_names)
	loo_compare([n => loos_prior[n] for n in ["R2D2", "Scaled normal", "Horseshoe", "Wide normal"]])
end

# ╔═╡ 483fecc9-fa73-4bee-baa2-a155e959e25b
let d = loos_prior["R2D2"] .- loos_prior["Wide normal"]
	(Pr_R2D2_better_than_wide_normal = round(cdf(Normal(), sum(d) / sqrt(length(d) * var(d))); digits = 2),)
end

# ╔═╡ 03fba185-e25e-4e1f-8c8d-d4eaa7c833b1
md"
Book: compared to R2D2, scaled normal -0.4 (1.6), horseshoe -0.5 (0.5) and wide normal -4.1 (2.6); R2D2 is better than the wide normal prior with probability 0.94.
"

# ╔═╡ Cell order:
# ╠═de03035d-7d26-47c8-a6aa-97ca28d3cfb1
# ╠═f7a0a283-4cda-473d-a588-949bb4ead335
# ╠═872943b4-b245-42ce-95fc-72a0024cdb4f
# ╟─0aed8849-1ae4-4302-a896-ab97b3ee0588
# ╟─6d6d64bb-8135-4f75-9240-e9bcffd20a26
# ╠═e849d8c7-9239-4bf6-9d75-817fb59d26fc
# ╟─5149f850-e6ad-475e-a0d5-561bf8d4e29a
# ╠═ba594157-098c-4f92-af62-5f6141c67e77
# ╠═8cd41d77-4712-4e83-ab9e-b485e0c84315
# ╟─38a7c061-98d6-40bb-b0cf-68ab3e71b0a7
# ╟─ae25d4fc-7f77-4e91-8eab-d33b53992c1e
# ╟─42e66c65-dcf8-437b-982f-c53151058ef2
# ╠═c6d867b7-148c-4488-9924-1dd7c98470de
# ╠═4be02848-fb77-43d5-9b8f-f03244504d6c
# ╠═ef66f576-ff66-40ff-96a5-dab210d91adc
# ╠═6f73c62d-bfdd-4830-8528-4de2c75fc24a
# ╟─e4ce06c1-3598-42c4-af9c-823c7c900f0d
# ╠═0323d5b5-af28-4659-91db-5d173a302912
# ╠═10e4af0a-8f9a-475c-97a5-8876f2bb992e
# ╟─78eaebbb-32ed-4ea3-b072-ee6a3f17afa0
# ╟─bafd14ae-251c-4c26-9b21-429e78a3f81a
# ╠═b4422397-f839-4500-9ea1-7f29f4b13459
# ╠═05b5fb8a-0374-4388-8485-62aa9c102456
# ╠═22a42f6d-04cb-4dfe-8359-2d52800c9063
# ╠═ee3cacbc-807e-474e-a3ce-85d475fb0123
# ╟─e6e61470-da69-44db-928d-010f8ba40512
# ╠═49727667-8c86-4db4-8984-c73cfb7a392f
# ╠═d084b9b9-7cfc-4581-b1de-9410dde93156
# ╟─a4c9fae3-6643-45cb-afb2-9d28a3d3a5f0
# ╠═b88cf417-b06c-4330-a9ea-18f03a4fec2a
# ╟─8c8e9551-5123-4647-a538-6a66b5e03e70
# ╠═5e364250-0d85-4811-a5e1-b41f75cbe107
# ╠═483fecc9-fa73-4bee-baa2-a155e959e25b
# ╟─03fba185-e25e-4e1f-8c8d-d4eaa7c833b1
