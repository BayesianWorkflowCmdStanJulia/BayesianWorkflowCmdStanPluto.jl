### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ b8f20424-89dd-4a97-84c8-fd464292c7c2
using Pkg

# ╔═╡ 4d860b92-11c9-4e9f-9fc6-820c8d438a0c
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ a4d72695-61c2-4b5a-abde-6fff1cc6f02c
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ c6327da7-49dd-465d-b20a-2b85f140d88a
md" ## Chapter 28.3-28.4 - Models for regression coefficients and variable selection, student grades: marginal posteriors and model checking."

# ╔═╡ 71f8c3d8-287a-4cea-b0d5-831fdf19936b
md" ##### Set page layout for notebook."

# ╔═╡ 4aaff7c8-8328-41f1-9962-460f253bc0b7
notebook_layout()

# ╔═╡ 3a6411b5-7c70-4ec3-b125-7a81e4e945d2
md"""
The model with the R2D2 prior for the median math exam scores: marginal posteriors of the coefficients, the joint posterior of two nearly collinear coefficients, and posterior predictive checks.
"""

# ╔═╡ b33ef4d0-68a1-47a5-aaab-5b9c3bd0b27d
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

# ╔═╡ 4b05dd6a-5eb0-46d2-b12c-34a1ba224d06
# data for the Stan programs, with brms' default priors for the intercept and the residual scale
standata(d; kw...) = (N = length(d.y), K = size(d.X, 2), X = d.X, y = d.y, loc_alpha = median(d.y),
	scale_alpha = max(2.5, mad(d.y; normalize = true)), scale_sigma = max(2.5, mad(d.y; normalize = true)), kw...);

# ╔═╡ aa6333d0-5162-4eba-83dc-261d990f5748
r2d2_prior = (mean_R2 = 1 / 3, prec_R2 = 3.0, cons_D2 = 0.5);

# ╔═╡ 59264452-b2a3-4528-a074-f6c98c8d2ca5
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

# ╔═╡ 10868931-c4bc-4eeb-afdb-6607e8e96e31
begin
	fit_m = stan(StanModel("student_r2d2", stan_r2d2), Sample(); data = standata(mat; r2d2_prior...), seed = 1)
	post_m = DataFrame(fit_m)
	B_m = Matrix(post_m[:, ["b.$k" for k in 1:26]])
	mu_m = post_m.alpha .+ B_m * mat.X'
	ll_m = Matrix(post_m[:, r"^log_lik\."])
	(bayes_R2 = round(mean(post_m.R2); digits = 2), divergent = sum(sampler_diagnostics(fit_m).divergent))
end

# ╔═╡ 236fa455-2921-418a-aab8-14dc24403287
md" ### 28.3 Marginal posteriors."

# ╔═╡ b35601b5-6cef-44ce-99ce-0e75b0071424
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

# ╔═╡ 14045624-848f-4221-bb58-fd1c231b761b
let
	f = Figure(; size = (700, 650))
	ax = Axis(f[1, 1]; xlabel = "Coefficient")
	areas!(ax, B_m, predictors)
	xlims!(ax, -1.5, 1.5)
	f
end

# ╔═╡ 392af271-17f8-4302-957d-51c9f96449ce
md"
Figure 28.4: marginal posteriors of the coefficients with the R2D2 prior. Many are shrunk toward 0.
"

# ╔═╡ 019871d5-0358-44e6-9360-13a2298c9494
let
	f = Figure(; size = (450, 400))
	ax = Axis(f[1, 1]; xlabel = "Medu", ylabel = "Fedu")
	scatter!(ax, post_m[:, "b.7"], post_m[:, "b.8"]; color = (:black, 0.2), markersize = 3)
	vlines!(ax, [0]; color = :grey); hlines!(ax, [0]; color = :grey)
	f
end

# ╔═╡ 9fc6a163-5303-4846-8485-185ce63ff141
(posterior_correlation = round(cor(post_m[:, "b.7"], post_m[:, "b.8"]); digits = 2),
 correlation_Medu_Fedu = round(cor(mat.X[:, 7], mat.X[:, 8]); digits = 2),
 Pr_both_below_0_1 = mean(abs.(post_m[:, "b.7"]) .< 0.1 .&& abs.(post_m[:, "b.8"]) .< 0.1))

# ╔═╡ ca0f494a-1228-40be-ade1-2988b937a989
md"
Figure 28.5: posterior draws of the coefficients of mother's and father's education. The marginals overlap 0, but jointly there is little mass near (0, 0), because the two predictors are correlated.
"

# ╔═╡ c8985322-4a6c-49db-bc19-d21a37b5dd07
md" ### 28.4 Model checking."

# ╔═╡ 573c7883-9c69-4f99-89df-82223fb8a893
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

# ╔═╡ 292cc181-008a-4ecf-b320-d6e58cbaa8e5
begin
	yrep_m = let rng = Xoshiro(1)
		mu_m .+ post_m.sigma .* randn(rng, size(mu_m))
	end
	pit_m = loo_pit(yrep_m, mat.y, ll_m)
	(Pr_yrep_above_20 = round(mean(yrep_m .> 20); digits = 4), max_y = maximum(mat.y))
end

# ╔═╡ 17485cf1-fcef-489d-89eb-e55254ee5ed7
let
	f = Figure(; size = (1000, 350))
	ax = Axis(f[1, 1]; title = "a) y and 5 draws of y_rep", xlabel = "Median math exam score")
	bins = range(0, 26; step = 1)
	hist!(ax, mat.y; bins, color = (:black, 0.6), label = "y")
	for s in 1:5
		stephist!(ax, yrep_m[s * 800, :]; bins, color = (:steelblue, 0.8), label = s == 1 ? "y_rep" : nothing)
	end
	vlines!(ax, [20]; color = :red, linestyle = :dash)
	axislegend(ax; position = :lt)
	ax2 = Axis(f[1, 2]; title = "b) LOO-PIT ECDF difference", xlabel = "LOO-PIT")
	pit_ecdf!(ax2, pit_m; difference = true)
	f
end

# ╔═╡ c644712b-8c3a-48d8-9e79-30ad28a88662
md"
Figure 28.6: (a) draws from the posterior predictive distribution can exceed the maximum score of 20; (b) the LOO-PIT ECDF difference plot (95% simultaneous band) shows the normal model is otherwise approximately calibrated. The book uses the Pareto smoothed POT test of bayesplot (p = 0.27); here the band of `pit_ecdf_band` is used.
"

# ╔═╡ Cell order:
# ╠═b8f20424-89dd-4a97-84c8-fd464292c7c2
# ╠═4d860b92-11c9-4e9f-9fc6-820c8d438a0c
# ╠═a4d72695-61c2-4b5a-abde-6fff1cc6f02c
# ╟─c6327da7-49dd-465d-b20a-2b85f140d88a
# ╟─71f8c3d8-287a-4cea-b0d5-831fdf19936b
# ╠═4aaff7c8-8328-41f1-9962-460f253bc0b7
# ╟─3a6411b5-7c70-4ec3-b125-7a81e4e945d2
# ╠═b33ef4d0-68a1-47a5-aaab-5b9c3bd0b27d
# ╠═4b05dd6a-5eb0-46d2-b12c-34a1ba224d06
# ╠═aa6333d0-5162-4eba-83dc-261d990f5748
# ╠═59264452-b2a3-4528-a074-f6c98c8d2ca5
# ╠═10868931-c4bc-4eeb-afdb-6607e8e96e31
# ╟─236fa455-2921-418a-aab8-14dc24403287
# ╠═b35601b5-6cef-44ce-99ce-0e75b0071424
# ╠═14045624-848f-4221-bb58-fd1c231b761b
# ╟─392af271-17f8-4302-957d-51c9f96449ce
# ╠═019871d5-0358-44e6-9360-13a2298c9494
# ╠═9fc6a163-5303-4846-8485-185ce63ff141
# ╟─ca0f494a-1228-40be-ade1-2988b937a989
# ╟─c8985322-4a6c-49db-bc19-d21a37b5dd07
# ╠═573c7883-9c69-4f99-89df-82223fb8a893
# ╠═292cc181-008a-4ecf-b320-d6e58cbaa8e5
# ╠═17485cf1-fcef-489d-89eb-e55254ee5ed7
# ╟─c644712b-8c3a-48d8-9e79-30ad28a88662
