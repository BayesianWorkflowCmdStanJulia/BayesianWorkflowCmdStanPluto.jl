### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 869b20fb-0a51-48e9-ac97-3396a1150f4d
using Pkg

# ╔═╡ fb5f756e-c0b1-4879-ae34-2e240de81972
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ a94b4d9b-0800-4544-8e7f-770db6fb2fe9
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 35171318-a7ab-4708-8c8e-db3d56aa22ea
md" ## Chapter 7.2 - Prediction, generalization, and causal inference: causal inference as generalization."

# ╔═╡ 93b98bf6-0b96-4ae1-821b-ca79b71074a1
md" ##### Set page layout for notebook."

# ╔═╡ 95c4408d-972b-4637-904b-b4e5352e1892
notebook_layout()

# ╔═╡ 030659c8-6cdc-4bac-96dc-a5692ded4373
md"""
Section 7.2 of the book, following `misc/chapter_07/section_07_02` and its three Stan programs: sample and population average treatment effects (SATE and PATE) by regression and poststratification (Figures 7.7 and 7.8), the same for a logistic regression, and a series of four logistic models. The example of direct and indirect effects and exercise 7.1 are not in the book's code; they are written here from the text.
"""

# ╔═╡ e8997dc0-7054-46bb-819f-6b5c6cd67e02
md" ### Simulated data with an interaction and unbalanced treatment assignment."

# ╔═╡ d35d423d-fe4f-4ad9-81b2-1ac6c6eb92bc
md"
``y_i \sim \text{normal}(b_1 + b_2 x_i + b_3 z_i + b_4 x_i z_i, \sigma)`` with ``b = (0.1, 0.2, -3, 0.4)`` and ``\sigma = 0.5``; ``x`` is uniform on (0, 10), and units with higher ``x`` are more likely to be treated: ``\Pr(z = 1) = \text{logit}^{-1}(x - 5)``. The population for poststratification has ``x \sim \text{normal}(6, 2)``, deliberately different from the sample.
"

# ╔═╡ ef813456-9c67-4d85-b28c-66922246444f
begin
	rng = Xoshiro(123)
	N = 200
	x = 10 .* rand(rng, N)
	z = Float64.(rand(rng, N) .< logistic.(x .- 5))
	b_true = [0.1, 0.2, -3, 0.4]
	y = b_true[1] .+ b_true[2] .* x .+ b_true[3] .* z .+ b_true[4] .* x .* z .+ 0.5 .* randn(rng, N)
	N_pop = 5000
	x_pop = 6 .+ 2 .* randn(rng, N_pop)
	n_pop = ones(N_pop)
	(true_SATE = b_true[3] + b_true[4] * mean(x), true_PATE = b_true[3] + b_true[4] * mean(x_pop))
end

# ╔═╡ baac18bf-428c-416c-8cd0-91bf570479f5
md" #### Figure 7.7: the simulated data; open circles are treated, dots are controls."

# ╔═╡ 8b8186f9-123c-4343-b18d-dc5282ae93c4
let
	f = Figure(; size = (650, 450))
	ax = Axis(f[1, 1]; xlabel = "Pre-treatment predictor, x", ylabel = "Outcome, y")
	scatter!(ax, x[z .== 0], y[z .== 0]; color = :black, markersize = 6, label = "control")
	scatter!(ax, x[z .== 1], y[z .== 1]; color = :white, strokecolor = :black, strokewidth = 1, markersize = 7, label = "treated")
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ 32a30285-df9f-471f-b4ee-4536a05e13c6
md" ### Estimating the population average treatment effect using regression and poststratification."

# ╔═╡ d3a1aa45-94e1-441a-b189-cd0a84a15265
stan_mrp_demo = "
functions {
  vector Ey(vector b, vector x, vector z) {
    return b[1] + b[2]*x + b[3]*z + b[4]*x.*z;
  }
}
data {
  int<lower=0> N, K;
  vector[N] x, y, z;
  int N_pop;
  vector[N_pop] x_pop, n_pop;
}
parameters {
  vector[K] b;
  real<lower=0> sigma;
}
model {
  y ~ normal(Ey(b, x, z), sigma);
}
generated quantities {
  real SATE = mean(Ey(b, x, rep_vector(1, N)) - Ey(b, x, rep_vector(0, N)));
  real PATE = sum(n_pop .* (Ey(b, x_pop, rep_vector(1, N_pop)) - 
                            Ey(b, x_pop, rep_vector(0, N_pop)))) / sum(n_pop);
}
";

# ╔═╡ 1e45ea1c-c263-4977-b43c-cdde7ade6769
begin
	causal_data = (N = N, K = 4, x = x, y = y, z = z, N_pop = N_pop, x_pop = x_pop, n_pop = n_pop)
	fit_linear = stan(StanModel("mrp_demo", stan_mrp_demo), Sample(); data = causal_data, seed = 1)
	fit_summary(fit_linear, [:b, :sigma, :SATE, :PATE])[:, [:name, :Mean, :StdDev, Symbol("5%"), Symbol("95%"), :R_hat]]
end

# ╔═╡ f3e13b89-75d0-4290-b92c-af804fbdf1b8
md"
The book gets SATE ``-0.96 \pm 0.10`` and PATE ``-0.60 \pm 0.11`` for its simulated data; compare the estimates here with the true values above for these data. In the population ``x`` is larger on average, where the treatment effect ``b_3 + b_4 x`` is closer to zero.

Adding quadratic terms in ``x``, also interacted with ``z`` (``K = 6``):
"

# ╔═╡ 24a9d7f7-7b2e-45a7-919b-f76cdce09db8
stan_mrp_demo_quadratic = "
functions {
  vector Ey(vector b, vector x, vector z) {
    return b[1] + b[2]*x + b[3]*z + b[4]*x.*z + b[5]*(x^2) + b[6]*(x^2).*z;
  }
}
data {
  int<lower=0> N, K;
  vector[N] x, y, z;
  int N_pop;
  vector[N_pop] x_pop, n_pop;
}
parameters {
  vector[K] b;
  real<lower=0> sigma;
}
model {
  y ~ normal(Ey(b, x, z), sigma);
}
generated quantities {
  real SATE = mean(Ey(b, x, rep_vector(1, N)) - Ey(b, x, rep_vector(0, N)));
  real PATE = sum(n_pop .* (Ey(b, x_pop, rep_vector(1, N_pop)) - 
                            Ey(b, x_pop, rep_vector(0, N_pop)))) / sum(n_pop);
}
";

# ╔═╡ e3ecc135-d878-4b9f-858e-12772ffd34fe
begin
	fit_quadratic = stan(StanModel("mrp_demo_quadratic", stan_mrp_demo_quadratic), Sample();
		data = merge(causal_data, (K = 6,)), seed = 1)
	post_quadratic = posterior_df(fit_quadratic)
	fit_summary(fit_quadratic, [:b, :sigma, :SATE, :PATE])[:, [:name, :Mean, :StdDev, Symbol("5%"), Symbol("95%"), :R_hat]]
end

# ╔═╡ 12b34cc6-a467-4b9a-b9af-dbb4a27eea59
md"
The book gets ``-1.01 \pm 0.14`` and ``-0.61 \pm 0.13``: similar estimates with larger uncertainties.
"

# ╔═╡ fb0c17a9-d8b8-4a59-ba3d-a599904427de
md" #### Figure 7.8: the posterior correlation of ``\beta_6`` (the ``x^2 z`` interaction) with SATE and PATE."

# ╔═╡ 1a36a1ce-1785-452e-8f13-984a2539f7be
let
	f = Figure(; size = (1000, 380))
	ax = Axis(f[1, 1]; xlabel = "β₆", ylabel = "SATE")
	scatter!(ax, post_quadratic[:, "b.6"], post_quadratic.SATE; color = (:blue, 0.4), markersize = 2)
	ax = Axis(f[1, 2]; xlabel = "β₆", ylabel = "PATE")
	scatter!(ax, post_quadratic[:, "b.6"], post_quadratic.PATE; color = (:red, 0.4), markersize = 2)
	f
end

# ╔═╡ 5ee09786-24c3-46c8-9095-4ee8bf162a87
md" ### Estimating average treatment effects for a nonlinear model."

# ╔═╡ 1af66ea8-4180-4c6a-a005-354c7c076736
md"
The same with a binary outcome, ``y > 0``, and a logistic regression with flat priors (`mrp_demo_logit.stan`). The book gets SATE ``-0.42 \pm 0.02`` and PATE ``-0.29 \pm 0.03`` on the probability scale; its ``b_3`` is about -20, because the treated and control groups are nearly separated.
"

# ╔═╡ 0845f210-d92b-4793-b358-13b931fa4335
stan_mrp_demo_logit = "
functions {
  vector Ey(vector b, vector x, vector z) {
    return inv_logit(b[1] + b[2]*x + b[3]*z + b[4]*x.*z);
  }
}
data {
  int<lower=0> N, K;
  vector[N] x, z;
  array[N] int y;
  int N_pop;
  vector[N_pop] x_pop, n_pop;
}
parameters {
  vector[K] b;
}
model {
  y ~ bernoulli(Ey(b, x, z));
}
generated quantities{
  real SATE = mean(Ey(b, x, rep_vector(1, N)) - Ey(b, x, rep_vector(0, N)));
  real PATE = sum(n_pop .* (Ey(b, x_pop, rep_vector(1, N_pop)) - 
                            Ey(b, x_pop, rep_vector(0, N_pop)))) / sum(n_pop);
}
";

# ╔═╡ 8c21ac2e-8e5c-4923-b20a-cdd8c6348953
begin
	y_binary = Int.(y .> 0)
	fit_logit = stan(StanModel("mrp_demo_logit", stan_mrp_demo_logit), Sample();
		data = merge(causal_data, (y = y_binary,)), seed = 1)
	fit_summary(fit_logit, [:b, :SATE, :PATE])[:, [:name, :Mean, :StdDev, Symbol("5%"), Symbol("95%"), :R_hat]]
end

# ╔═╡ 91994755-bbb1-4777-bd86-8512f9c19fda
md" #### A series of four logistic models."

# ╔═╡ b7a5a570-9324-484a-80a6-c8664de19ab9
md"
As in the book's code: ``z`` only; ``x + z``; ``x * z``; ``(x + x^2) * z``, here as one Stan program with a design matrix and weakly informative priors in the style of `stan_glm` (normal(0, 2.5) on the intercept, normal(0, ``2.5/\text{sd}(X_k)``) on the coefficients). SATE and PATE are computed from the draws, averaging ``\text{logit}^{-1}(X_1\beta) - \text{logit}^{-1}(X_0\beta)`` over the sample and over the population.
"

# ╔═╡ 6c432303-9c94-4ef1-a646-1eacaf40eec0
stan_logistic_glm = "
data {
  int<lower=0> N, K;
  matrix[N, K] X;
  array[N] int<lower=0, upper=1> y;
  vector<lower=0>[K] prior_scale;
}
parameters {
  real alpha;
  vector[K] beta;
}
model {
  alpha ~ normal(0, 2.5);
  beta ~ normal(0, prior_scale);
  y ~ bernoulli_logit(alpha + X * beta);
}
";

# ╔═╡ 6474180f-4208-45ac-9e3c-0af6204a14d0
begin
	designs = [
		(xx, zz) -> hcat(zz),
		(xx, zz) -> hcat(xx, zz),
		(xx, zz) -> hcat(xx, zz, xx .* zz),
		(xx, zz) -> hcat(xx, xx .^ 2, zz, xx .* zz, xx .^ 2 .* zz)]
	m_glm = StanModel("logistic_glm", stan_logistic_glm)
	function ate_draws(design, post, xx)
		α = post.alpha
		β = Matrix(select(post, r"^beta\."))
		X1, X0 = design(xx, ones(length(xx))), design(xx, zeros(length(xx)))
		vec(mean(logistic.(α' .+ X1 * β') .- logistic.(α' .+ X0 * β'); dims = 1))
	end
	ate_table = DataFrame(map(enumerate(designs)) do (i, design)
		X = design(x, z)
		post = posterior_df(stan(m_glm, Sample(); seed = i,
			data = (N = N, K = size(X, 2), X = X, y = y_binary, prior_scale = 2.5 ./ vec(std(X; dims = 1)))))
		sate, pate = ate_draws(design, post, x), ate_draws(design, post, x_pop)
		(model = i, SATE = mean(sate), SATE_sd = std(sate), PATE = mean(pate), PATE_sd = std(pate))
	end)
end

# ╔═╡ fbe42279-97d3-431d-8676-662138ad809e
let
	f = Figure(; size = (650, 420))
	ax = Axis(f[1, 1]; xlabel = "Model", ylabel = "Estimated treatment effects", xticks = 1:4)
	for (col, sd, color, shift) in [(:SATE, :SATE_sd, :blue, -0.03), (:PATE, :PATE_sd, :red, 0.03)]
		xs = (1:4) .+ shift
		for i in 1:4
			m, s = ate_table[i, col], ate_table[i, sd]
			lines!(ax, [xs[i], xs[i]], [m - 2s, m + 2s]; color, linewidth = 0.7)
			lines!(ax, [xs[i], xs[i]], [m - s, m + s]; color, linewidth = 3)
		end
		scatterlines!(ax, xs, ate_table[:, col]; color, label = string(col))
	end
	axislegend(ax)
	f
end

# ╔═╡ 4653df1f-d201-4e1d-8c92-fd38e3d435c9
md"
Model 1 ignores ``x``: the treated units have higher ``x``, and hence higher outcomes, which hides the negative effect of the treatment, so the estimate is near zero. Adjusting for ``x`` (model 2) recovers it, and SATE and PATE differ because the population has larger values of ``x``. In the logistic models, SATE and PATE differ even without an interaction (model 2), since the effect on the probability scale depends on where on the curve a unit is.
"

# ╔═╡ 54b44f43-5bbf-4333-ad51-2c79ea391451
md" ### Direct and indirect effects."

# ╔═╡ a9a47f72-b3d2-40e5-ab0d-5dcb2d6085e0
md"
A simulated example of the procedure in the book: the treatment ``z`` affects ``y`` directly and through a mediator ``u``:

``u = 1 + 2z + 0.5x + \text{normal}(0, 1)``, ``\quad y = 0.5 + z + 0.8u + 0.3x + \text{normal}(0, 1)``,

so the direct effect is 1 and the total effect ``1 + 0.8 \times 2 = 2.6``. For each posterior draw, the generated quantities simulate ``u`` under control and then ``y`` under control and under treatment with that same ``u`` (the direct effect), and ``y`` under treatment with ``u`` simulated under treatment (the total effect).
"

# ╔═╡ 43f5d578-d2aa-43de-8ec7-755936f8f62d
begin
	rng_med = Xoshiro(7)
	n_med = 500
	x_m = randn(rng_med, n_med)
	z_m = Float64.(rand(rng_med, n_med) .< 0.5)
	u_m = 1 .+ 2 .* z_m .+ 0.5 .* x_m .+ randn(rng_med, n_med)
	y_m = 0.5 .+ z_m .+ 0.8 .* u_m .+ 0.3 .* x_m .+ randn(rng_med, n_med)
end;

# ╔═╡ 7962a9d1-a0e3-4bcd-9b2d-79b2ed67b80f
stan_mediation = "
data {
  int<lower=0> N;
  vector[N] x, z, u, y;
}
parameters {
  vector[3] c;      // u ~ c1 + c2 z + c3 x
  vector[4] d;      // y ~ d1 + d2 z + d3 u + d4 x
  real<lower=0> sigma_u, sigma_y;
}
model {
  c ~ normal(0, 5);
  d ~ normal(0, 5);
  sigma_u ~ exponential(1);
  sigma_y ~ exponential(1);
  u ~ normal(c[1] + c[2] * z + c[3] * x, sigma_u);
  y ~ normal(d[1] + d[2] * z + d[3] * u + d[4] * x, sigma_y);
}
generated quantities {
  real direct_effect;
  real total_effect;
  {
    vector[N] u0, u1, y0, y1_direct, y1_total;
    for (i in 1:N) {
      u0[i] = normal_rng(c[1] + c[3] * x[i], sigma_u);
      u1[i] = normal_rng(c[1] + c[2] + c[3] * x[i], sigma_u);
      y0[i] = normal_rng(d[1] + d[3] * u0[i] + d[4] * x[i], sigma_y);
      y1_direct[i] = normal_rng(d[1] + d[2] + d[3] * u0[i] + d[4] * x[i], sigma_y);
      y1_total[i] = normal_rng(d[1] + d[2] + d[3] * u1[i] + d[4] * x[i], sigma_y);
    }
    direct_effect = mean(y1_direct - y0);
    total_effect = mean(y1_total - y0);
  }
}
";

# ╔═╡ ab5fc538-97a7-4d93-9256-715093f0bce9
begin
	fit_med = stan(StanModel("mediation", stan_mediation), Sample(); seed = 1,
		data = (N = n_med, x = x_m, z = z_m, u = u_m, y = y_m))
	fit_summary(fit_med, [:direct_effect, :total_effect])[:, [:name, :Mean, :StdDev, Symbol("5%"), Symbol("95%")]]
end

# ╔═╡ 898a3eed-eaf8-42b4-ba6b-3fe46e86a6ff
md"
The estimates are within about 1.5 posterior sd of the true values 1 and 2.6. A regression of ``y`` on ``z`` and ``x`` alone would estimate the total effect; including the mediator ``u`` as a predictor and reading off the coefficient of ``z`` gives the direct effect. The simulation procedure gives both, and works the same way when the models are nonlinear and no single coefficient is the answer.
"

# ╔═╡ 604ddc60-b0fe-4ceb-b117-de192e3c7035
md" ### Exercise 7.1: a superpopulation average treatment effect by bootstrapping the predictors."

# ╔═╡ 1016879a-22e1-4d1a-b9ad-30bd80e3d511
md"
For the linear model above, recompute the average treatment effect for each posterior draw over a bootstrap resample of the sample's ``x`` values. The point estimate stays the same as the SATE, while the uncertainty grows to include the sampling variation of ``x``.
"

# ╔═╡ 747a9c95-0405-481b-8e70-39ad4aac3dee
let
	post = posterior_df(fit_linear)
	rng = Xoshiro(11)
	super = [post[s, "b.3"] + post[s, "b.4"] * mean(x[rand(rng, 1:N, N)]) for s in 1:nrow(post)]
	(SATE = (mean = mean(post.SATE), sd = std(post.SATE)), superpopulation = (mean = mean(super), sd = std(super)))
end

# ╔═╡ Cell order:
# ╠═869b20fb-0a51-48e9-ac97-3396a1150f4d
# ╠═fb5f756e-c0b1-4879-ae34-2e240de81972
# ╠═a94b4d9b-0800-4544-8e7f-770db6fb2fe9
# ╟─35171318-a7ab-4708-8c8e-db3d56aa22ea
# ╟─93b98bf6-0b96-4ae1-821b-ca79b71074a1
# ╠═95c4408d-972b-4637-904b-b4e5352e1892
# ╟─030659c8-6cdc-4bac-96dc-a5692ded4373
# ╟─e8997dc0-7054-46bb-819f-6b5c6cd67e02
# ╟─d35d423d-fe4f-4ad9-81b2-1ac6c6eb92bc
# ╠═ef813456-9c67-4d85-b28c-66922246444f
# ╟─baac18bf-428c-416c-8cd0-91bf570479f5
# ╠═8b8186f9-123c-4343-b18d-dc5282ae93c4
# ╟─32a30285-df9f-471f-b4ee-4536a05e13c6
# ╠═d3a1aa45-94e1-441a-b189-cd0a84a15265
# ╠═1e45ea1c-c263-4977-b43c-cdde7ade6769
# ╟─f3e13b89-75d0-4290-b92c-af804fbdf1b8
# ╠═24a9d7f7-7b2e-45a7-919b-f76cdce09db8
# ╠═e3ecc135-d878-4b9f-858e-12772ffd34fe
# ╟─12b34cc6-a467-4b9a-b9af-dbb4a27eea59
# ╟─fb0c17a9-d8b8-4a59-ba3d-a599904427de
# ╠═1a36a1ce-1785-452e-8f13-984a2539f7be
# ╟─5ee09786-24c3-46c8-9095-4ee8bf162a87
# ╟─1af66ea8-4180-4c6a-a005-354c7c076736
# ╠═0845f210-d92b-4793-b358-13b931fa4335
# ╠═8c21ac2e-8e5c-4923-b20a-cdd8c6348953
# ╟─91994755-bbb1-4777-bd86-8512f9c19fda
# ╟─b7a5a570-9324-484a-80a6-c8664de19ab9
# ╠═6c432303-9c94-4ef1-a646-1eacaf40eec0
# ╠═6474180f-4208-45ac-9e3c-0af6204a14d0
# ╠═fbe42279-97d3-431d-8676-662138ad809e
# ╟─4653df1f-d201-4e1d-8c92-fd38e3d435c9
# ╟─54b44f43-5bbf-4333-ad51-2c79ea391451
# ╟─a9a47f72-b3d2-40e5-ab0d-5dcb2d6085e0
# ╠═43f5d578-d2aa-43de-8ec7-755936f8f62d
# ╠═7962a9d1-a0e3-4bcd-9b2d-79b2ed67b80f
# ╠═ab5fc538-97a7-4d93-9256-715093f0bce9
# ╟─898a3eed-eaf8-42b4-ba6b-3fe46e86a6ff
# ╟─604ddc60-b0fe-4ceb-b117-de192e3c7035
# ╟─1016879a-22e1-4d1a-b9ad-30bd80e3d511
# ╠═747a9c95-0405-481b-8e70-39ad4aac3dee
