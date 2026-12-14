### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 39ea09fb-d0eb-4e74-8b05-48fc8b3044f3
using Pkg

# ╔═╡ 5bd9da2f-fd77-4cb5-a9a2-ce92ec61473e
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 70136614-2a99-4312-b4df-bba61087aecc
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 97b01c6f-0ca0-4750-8f1c-b385cd11df6c
md" ## Chapter 28.5 - Models for regression coefficients and variable selection, student grades: projection predictive variable selection."

# ╔═╡ 83f1babb-9306-4753-bad1-e341b167cd3b
md" ##### Set page layout for notebook."

# ╔═╡ a2185792-76f1-4e46-91cd-4c4f4024e4ab
notebook_layout()

# ╔═╡ 3a21ef66-c30b-4548-a3c0-a098a8565c84
md"""
The R2D2 models are the reference models. Projection predictive variable selection finds the smallest sets of predictors whose projected predictive distributions are close to that of the reference model, for the math and the Portuguese grades.
"""

# ╔═╡ e97e81ec-681b-4043-967c-de6ab9e84362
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

# ╔═╡ 847f7daf-030c-47b7-a63c-c843d84ccece
# data for the Stan programs, with brms' default priors for the intercept and the residual scale
standata(d; kw...) = (N = length(d.y), K = size(d.X, 2), X = d.X, y = d.y, loc_alpha = median(d.y),
	scale_alpha = max(2.5, mad(d.y; normalize = true)), scale_sigma = max(2.5, mad(d.y; normalize = true)), kw...);

# ╔═╡ c6f2b7c8-f8ff-4e9b-a112-a59d0492f1de
r2d2_prior = (mean_R2 = 1 / 3, prec_R2 = 3.0, cons_D2 = 0.5);

# ╔═╡ 976c3afe-4f8f-4076-9b49-5d629c2840a3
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

# ╔═╡ fcf857ae-dcb7-47d7-9c26-c68b8b96bdec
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

# ╔═╡ 6e811a0f-18d4-4bb5-8112-2c8a99918323
md"
The book uses projpred. For a Gaussian reference model the projection of a posterior draw onto a submodel is the least squares fit of the submodel to that draw's linear predictor; the projected residual variance adds the mean squared difference to the reference residual variance. The functions below implement this with 400 thinned draws (projpred clusters the draws), forward search on the posterior mean fit, PSIS-LOO along the full-data search path, and a validated search with all leave-one-out folds (the book uses subsampling LOO with 50 folds and a difference estimator).
"

# ╔═╡ 89dee1f6-efa0-4c4e-834b-ea897b888de1
begin
	# reference model: linear predictors M (N × S), residual scales, pointwise log-likelihoods and PSIS-LOO
	function reference(fit, d; ndraws = 400)
		post = DataFrame(fit)
		M = permutedims(post.alpha .+ Matrix(post[:, ["b.$k" for k in 1:size(d.X, 2)]]) * d.X')
		ll = Matrix(post[:, r"^log_lik\."])
		_, loos, _ = psisloo(ll)
		th = round.(Int, range(1, size(M, 2); length = ndraws))   # thinned draws used in the projections
		(; M, sigma = post.sigma, ll, loos, th, X = d.X, y = d.y)
	end
	# projection of the reference draws onto the submodel with the predictors vars, using the observations rows:
	# for a Gaussian model this is a least squares fit to each draw of the linear predictor
	function projection(ref, vars, rows = axes(ref.X, 1); cols = ref.th)
		Z = [ones(length(rows)) ref.X[rows, vars]]
		Mr = ref.M[rows, cols]
		beta = Z \ Mr
		sigma = sqrt.(ref.sigma[cols] .^ 2 .+ vec(mean(abs2, Mr .- Z * beta; dims = 1)))
		(; beta, sigma)
	end
	# forward search: add the predictor that brings the projection of the (weighted) mean fit closest to it
	function forward_search(ref, nmax, rows = axes(ref.X, 1); w = nothing)
		mu = w === nothing ? vec(mean(ref.M[rows, :]; dims = 2)) : ref.M[rows, ref.th] * w
		path = Int[]
		for _ in 1:nmax
			best, bj = Inf, 0
			for j in setdiff(axes(ref.X, 2), path)
				Z = [ones(length(rows)) ref.X[rows, [path; j]]]
				r = sum(abs2, mu .- Z * (Z \ mu))
				r < best && ((best, bj) = (r, j))
			end
			push!(path, bj)
		end
		path
	end
	function bb_R2(y, yhat; nb = 2000, rng = Xoshiro(1))
		e = y .- yhat
		map(1:nb) do _
			a = -log.(rand(rng, length(y))); a ./= sum(a)
			vw(v) = sum(a .* (v .- sum(a .* v)) .^ 2)
			1 - vw(e) / vw(y)
		end
	end
	summarize(k, name, dd, r2) = (size = k, predictor = name, elpd_diff = sum(dd), se = sqrt(length(dd) * var(dd)),
		R2 = mean(r2), R2_lo = quantile(r2, 0.05), R2_hi = quantile(r2, 0.95))
	# performance along the full-data search path, with PSIS-LOO of the projected draws (search not validated)
	function fast_varsel(ref, nmax)
		path = forward_search(ref, nmax)
		rows = map(0:nmax) do k
			vars = path[1:k]; p = projection(ref, vars)
			Z = [ones(length(ref.y)) ref.X[:, vars]]
			ll = permutedims(logpdf.(Normal.(Z * p.beta, permutedims(p.sigma)), ref.y))
			_, lo, _ = psisloo(ll)
			w, _ = psis_weights(ll)
			yhat = vec(sum(w .* (Z * p.beta)'; dims = 1))
			summarize(k, k == 0 ? "(Intercept)" : predictors[path[k]], lo .- ref.loos, bb_R2(ref.y, yhat))
		end
		(; path, table = DataFrame(rows))
	end
	# validated search: for each left-out observation, weight the reference draws with PSIS-LOO weights,
	# search and project without that observation, and predict it with the projected draws
	function loo_varsel(ref, nmax)
		N = length(ref.y)
		W, _ = psis_weights(ref.ll[ref.th, :])
		lpd = zeros(N, nmax + 1); yhat = zeros(N, nmax + 1); paths = Vector{Vector{Int}}(undef, N)
		Threads.@threads for i in 1:N
			rows = setdiff(1:N, i); w = W[:, i]
			paths[i] = path = forward_search(ref, nmax, rows; w)
			for k in 0:nmax
				p = projection(ref, path[1:k], rows)
				m = p.beta' * [1; ref.X[i, path[1:k]]]
				lpd[i, k + 1] = log(sum(w .* pdf.(Normal.(m, p.sigma), ref.y[i])))
				yhat[i, k + 1] = sum(w .* m)
			end
		end
		path = forward_search(ref, nmax)
		rows = map(0:nmax) do k
			merge(summarize(k, k == 0 ? "(Intercept)" : predictors[path[k]], lpd[:, k + 1] .- ref.loos, bb_R2(ref.y, yhat[:, k + 1])),
				(same_path = k == 0 ? 1.0 : mean(q[1:k] == path[1:k] for q in paths),))
		end
		(; path, paths, table = DataFrame(rows))
	end
	# smallest size whose elpd difference to the reference is within one standard error of 0 (projpred's default)
	suggest_size(t) = t.size[findfirst(t.elpd_diff .+ t.se .>= 0)]
end;

# ╔═╡ d48905f7-d89e-4ff8-ab8d-3739c7c9249a
function varsel_plot(vs, ref; title = "")
	t = vs.table
	ref_R2 = mean(bb_R2(ref.y, vec(sum(psis_weights(ref.ll)[1] .* ref.M'; dims = 1))))
	f = Figure(; size = (1000, 550))
	ax1 = Axis(f[1, 1]; title, ylabel = "elpd difference", xticks = (t.size, string.(t.size)))
	ax2 = Axis(f[2, 1]; ylabel = "R²", xlabel = "Submodel size (number of predictor terms)",
		xticks = (t.size, string.(t.size)))
	ax3 = Axis(f[2, 1]; xaxisposition = :top, xticks = (t.size, t.predictor), xticklabelrotation = pi / 4)
	hidespines!(ax3); hideydecorations!(ax3); linkxaxes!(ax2, ax3)
	z = 1.645
	hlines!(ax1, [0]; color = :red, linestyle = :dash)
	rangebars!(ax1, t.size, t.elpd_diff .- z .* t.se, t.elpd_diff .+ z .* t.se; color = :black)
	scatterlines!(ax1, t.size, t.elpd_diff; color = :black)
	hlines!(ax2, [ref_R2]; color = :red, linestyle = :dash)
	rangebars!(ax2, t.size, t.R2_lo, t.R2_hi; color = :black)
	scatterlines!(ax2, t.size, t.R2; color = :black)
	f
end;

# ╔═╡ 9e11bb16-178b-4cf8-8c2d-82b7824b5ac2
md" #### Math exam scores"

# ╔═╡ eb9edc88-110a-466f-bd4b-29b7fb802257
begin
	fit_m = stan(StanModel("student_r2d2", stan_r2d2), Sample(); data = standata(mat; r2d2_prior...), seed = 1)
	ref_m = reference(fit_m, mat)
	vs_m_fast = fast_varsel(ref_m, 26)
	predictors[vs_m_fast.path]
end

# ╔═╡ b6744aac-93f4-418f-a697-c9df6a4562b0
varsel_plot(vs_m_fast, ref_m; title = "Math: full-data search, PSIS-LOO along the search path")

# ╔═╡ d7e7a92d-ce43-48e6-bdd5-d44f27afd723
md"
Figure 28.8: the order in which the predictors are added, the elpd difference to the reference model (90% intervals) and ``R^2``. Without validating the search, the estimates can go above the reference model. Ten or fewer predictors seem sufficient.
"

# ╔═╡ 9798bcf9-0b6c-413a-a437-b25590ae69f4
begin
	t_m = @elapsed vs_m = loo_varsel(ref_m, 10)
	(seconds = round(t_m; digits = 1), suggested_size = suggest_size(vs_m.table), full_data_suggestion = suggest_size(vs_m_fast.table))
end

# ╔═╡ 05d829a6-a6de-4139-ae3e-35c2a8f2dc66
varsel_plot(vs_m, ref_m; title = "Math: validated search (all LOO folds)")

# ╔═╡ b3c4cb2d-e68d-495b-b078-8838950aa26e
vs_m.table

# ╔═╡ 815c354c-6481-4f87-a660-26e388163259
md"
Figure 28.9: with a validated search, the performance estimates take the search into account. The column `same_path` gives the fraction of the leave-one-out searches that agree with the full-data search up to that size.

The dip at size 2 is a selection effect that only the validated search shows: `higher` is relevant because of the 18 students who do not want to continue to higher education. When one of them is left out, the search often picks another predictor second (13 of those 18 folds), and that student is then predicted poorly.

The book finds failures as the most relevant predictor and a suggested size of 4. In the data file of the book's repository, the course-related predictors (traveltime to absences) appear to be those of the Portuguese course, and the correlation between failures and the median math grade is only -0.17 (it is -0.37 in the original math data). Here mother's education comes first, and more predictors are needed.
"

# ╔═╡ 4dce16cc-c137-48ee-bcd9-9b131a80d18f
begin
	nsel_m = suggest_size(vs_m.table)
	proj_m = projection(ref_m, vs_m.path[1:nsel_m])
	let
		f = Figure(; size = (600, 60 + 45 * nsel_m))
		ax = Axis(f[1, 1]; xlabel = "Projected coefficient")
		areas!(ax, permutedims(proj_m.beta[2:end, :]), predictors[vs_m.path[1:nsel_m]])
		f
	end
end

# ╔═╡ c9a152b4-e9f1-45a5-9824-6a696b92f3d5
md"
Figure 28.10: projected marginal posteriors of the coefficients of the selected predictors.
"

# ╔═╡ 497d57c5-81dd-4232-b184-74af84910e83
md" #### Portuguese exam scores"

# ╔═╡ 48772e0e-b28b-4cca-bc2e-40791814d5b4
begin
	fit_p = stan(StanModel("student_r2d2", stan_r2d2), Sample(); data = standata(por; r2d2_prior...), seed = 1)
	ref_p = reference(fit_p, por)
	post_p = DataFrame(fit_p)
	r2_p = bb_R2(por.y, vec(sum(psis_weights(ref_p.ll)[1] .* ref_p.M'; dims = 1)))
	(bayes_R2 = round.([mean(post_p.R2), std(post_p.R2)]; digits = 2), bayes_R2_95 = round.(quantile(post_p.R2, [0.025, 0.975]); digits = 2),
	 loo_R2 = round.([mean(r2_p), std(r2_p)]; digits = 2), loo_R2_95 = round.(quantile(r2_p, [0.025, 0.975]); digits = 2))
end

# ╔═╡ f0698437-be83-4c0c-b171-2fe183e99ed4
md"
Book: Bayesian ``R^2`` 0.31 (0.04), 95% interval (0.23, 0.38); LOO-``R^2`` 0.27 (0.04), (0.20, 0.34).
"

# ╔═╡ ce79926e-cba7-4a80-807b-f6a631ce2fe5
let
	f = Figure(; size = (700, 650))
	ax = Axis(f[1, 1]; xlabel = "Coefficient")
	areas!(ax, Matrix(post_p[:, ["b.$k" for k in 1:26]]), predictors)
	xlims!(ax, -1.5, 1.5)
	f
end

# ╔═╡ 62fbc238-08af-46fb-964a-c4a1d6a730c0
md"
Figure 28.11: marginal posteriors of the coefficients with the R2D2 prior, for the median Portuguese exam scores.
"

# ╔═╡ a3556717-33ce-4c57-818a-ac7cdaa3dec9
begin
	vs_p_fast = fast_varsel(ref_p, 26)
	varsel_plot(vs_p_fast, ref_p; title = "Portuguese: full-data search, PSIS-LOO along the search path")
end

# ╔═╡ 8a94367a-4906-47a2-ac9c-7f18d279ea1f
md"
Figure 28.12: the full-data search for the Portuguese scores.
"

# ╔═╡ 176167ac-526e-4e90-81e3-b21c0d5c7220
begin
	t_p = @elapsed vs_p = loo_varsel(ref_p, 10)
	(seconds = round(t_p; digits = 1), suggested_size = suggest_size(vs_p.table), full_data_suggestion = suggest_size(vs_p_fast.table))
end

# ╔═╡ 60a52d84-75d6-49c8-8a3a-e7d8805fa467
varsel_plot(vs_p, ref_p; title = "Portuguese: validated search (all LOO folds)")

# ╔═╡ 79187dc9-3451-48c5-b0dc-1b1864edf2d5
vs_p.table

# ╔═╡ c6249b66-58ae-4a44-957c-27654b000c53
md"
Figure 28.13: the validated search for the Portuguese scores. The book finds 7 predictors sufficient; the predictors selected for both subjects there are failures, Medu and schoolsup.
"

# ╔═╡ a74a5dcd-24f6-46d4-8370-d5be872e8f5a
begin
	nsel_p = suggest_size(vs_p.table)
	proj_p = projection(ref_p, vs_p.path[1:nsel_p])
	let
		f = Figure(; size = (600, 60 + 45 * nsel_p))
		ax = Axis(f[1, 1]; xlabel = "Projected coefficient")
		areas!(ax, permutedims(proj_p.beta[2:end, :]), predictors[vs_p.path[1:nsel_p]])
		f
	end
end

# ╔═╡ 796c6425-7688-4bee-8e9c-71b8c136e0cb
md"
Figure 28.14: projected marginal posteriors of the coefficients of the selected predictors for the Portuguese scores. The projected posterior masses are all away from zero.
"

# ╔═╡ 9362180d-1cb4-4b55-9967-818518288ca7
(math = predictors[vs_m.path[1:nsel_m]], portuguese = predictors[vs_p.path[1:nsel_p]],
 both = intersect(predictors[vs_m.path[1:nsel_m]], predictors[vs_p.path[1:nsel_p]]))

# ╔═╡ Cell order:
# ╠═39ea09fb-d0eb-4e74-8b05-48fc8b3044f3
# ╠═5bd9da2f-fd77-4cb5-a9a2-ce92ec61473e
# ╠═70136614-2a99-4312-b4df-bba61087aecc
# ╟─97b01c6f-0ca0-4750-8f1c-b385cd11df6c
# ╟─83f1babb-9306-4753-bad1-e341b167cd3b
# ╠═a2185792-76f1-4e46-91cd-4c4f4024e4ab
# ╟─3a21ef66-c30b-4548-a3c0-a098a8565c84
# ╠═e97e81ec-681b-4043-967c-de6ab9e84362
# ╠═847f7daf-030c-47b7-a63c-c843d84ccece
# ╠═c6f2b7c8-f8ff-4e9b-a112-a59d0492f1de
# ╠═976c3afe-4f8f-4076-9b49-5d629c2840a3
# ╠═fcf857ae-dcb7-47d7-9c26-c68b8b96bdec
# ╟─6e811a0f-18d4-4bb5-8112-2c8a99918323
# ╠═89dee1f6-efa0-4c4e-834b-ea897b888de1
# ╠═d48905f7-d89e-4ff8-ab8d-3739c7c9249a
# ╟─9e11bb16-178b-4cf8-8c2d-82b7824b5ac2
# ╠═eb9edc88-110a-466f-bd4b-29b7fb802257
# ╠═b6744aac-93f4-418f-a697-c9df6a4562b0
# ╟─d7e7a92d-ce43-48e6-bdd5-d44f27afd723
# ╠═9798bcf9-0b6c-413a-a437-b25590ae69f4
# ╠═05d829a6-a6de-4139-ae3e-35c2a8f2dc66
# ╠═b3c4cb2d-e68d-495b-b078-8838950aa26e
# ╟─815c354c-6481-4f87-a660-26e388163259
# ╠═4dce16cc-c137-48ee-bcd9-9b131a80d18f
# ╟─c9a152b4-e9f1-45a5-9824-6a696b92f3d5
# ╟─497d57c5-81dd-4232-b184-74af84910e83
# ╠═48772e0e-b28b-4cca-bc2e-40791814d5b4
# ╟─f0698437-be83-4c0c-b171-2fe183e99ed4
# ╠═ce79926e-cba7-4a80-807b-f6a631ce2fe5
# ╟─62fbc238-08af-46fb-964a-c4a1d6a730c0
# ╠═a3556717-33ce-4c57-818a-ac7cdaa3dec9
# ╟─8a94367a-4906-47a2-ac9c-7f18d279ea1f
# ╠═176167ac-526e-4e90-81e3-b21c0d5c7220
# ╠═60a52d84-75d6-49c8-8a3a-e7d8805fa467
# ╠═79187dc9-3451-48c5-b0dc-1b1864edf2d5
# ╟─c6249b66-58ae-4a44-957c-27654b000c53
# ╠═a74a5dcd-24f6-46d4-8370-d5be872e8f5a
# ╟─796c6425-7688-4bee-8e9c-71b8c136e0cb
# ╠═9362180d-1cb4-4b55-9967-818518288ca7
