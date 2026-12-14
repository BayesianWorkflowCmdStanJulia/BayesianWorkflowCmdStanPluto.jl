### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ c6390dff-6464-49b4-8fac-b9ba3181310b
using Pkg

# ╔═╡ fb86a62d-abb6-48cf-ae60-3f0dfd7e85d7
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ cf0f9a99-8da9-4993-9c70-6120c7341276
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ bf442478-7637-4244-8c8c-b925e4560afc
md" ## Chapter 8.2 - Visualizing and checking fitted models: posterior predictive checking."

# ╔═╡ a26beaa6-b262-458c-8853-ba2e55245327
md" ##### Set page layout for notebook."

# ╔═╡ 1669339b-cd28-466e-b629-fb608e237447
notebook_layout()

# ╔═╡ 0ba9d61c-5ac2-45c3-9816-c5729f32fde4
md"""
Section 8.2 of the book, following `misc/chapter_08/section_08_02` (`simple_ppc.R` and `kilpis_ppc.R`): simple graphical posterior predictive checks (Figure 8.5), PIT checks for the Kilpisjärvi temperature model (Figure 8.6), and the three kinds of replications in a hierarchical model. The book's code uses `brms` and `bayesplot`; here the models are written in Stan and the plots made with Makie. The data are simulated with Julia's random numbers, so they differ from the book's.
"""

# ╔═╡ 4226beec-3724-4374-919b-d740d0ac0247
md" ### Figure 8.5: four simple checks."

# ╔═╡ 1f9ba0cc-569d-486f-b0ba-609f25956e7d
md"
(A) A normal model fit to 15 values from a lognormal(3, 1) distribution. (B) A binomial model for 15 counts out of 7 that come from a beta-binomial distribution. (C, D) A binomial model for 70 counts out of 6, where the probability is 0.4 or 0.6 depending on a group that is not in the model.
"

# ╔═╡ 48950e93-251b-44de-8309-d618c49728ec
begin
	rng = Xoshiro(85524)
	y_lnorm = exp.(3 .+ randn(rng, 15))
	y_bb = [rand(rng, Binomial(7, rand(rng, Beta(3, 1)))) for _ in 1:15]
	high = rand(rng, 70) .< 0.5
	y_groups = [rand(rng, Binomial(6, h ? 0.6 : 0.4)) for h in high]
end;

# ╔═╡ e28e2e33-8147-4aec-823d-0ea38c5de438
stan_normal_rep = "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ student_t(3, 0, 100);
  sigma ~ student_t(3, 0, 50);
  y ~ normal(mu, sigma);
}
generated quantities {
  array[N] real y_rep = normal_rng(rep_vector(mu, N), sigma);
}
";

# ╔═╡ d30f9098-5483-455e-992b-9e2e4e9f2dc3
stan_binomial_rep = "
data {
  int<lower=0> N;
  int<lower=1> trials;
  array[N] int<lower=0, upper=trials> y;
}
parameters {
  real a;
}
model {
  a ~ student_t(3, 0, 2.5);
  y ~ binomial_logit(trials, a);
}
generated quantities {
  array[N] int y_rep = binomial_rng(rep_array(trials, N), rep_vector(inv_logit(a), N));
}
";

# ╔═╡ 81a981da-171d-4e78-b981-13b1c1d62174
begin
	y_rep(fit) = Matrix(select(posterior_df(fit), r"^y_rep\."))
	m_normal = StanModel("normal_rep", stan_normal_rep)
	m_binomial = StanModel("binomial_rep", stan_binomial_rep)
	yrep_lnorm = y_rep(stan(m_normal, Sample(); data = (N = 15, y = y_lnorm), seed = 1))
	yrep_bb = y_rep(stan(m_binomial, Sample(); data = (N = 15, trials = 7, y = y_bb), seed = 1))
	yrep_groups = y_rep(stan(m_binomial, Sample(); data = (N = 70, trials = 6, y = y_groups), seed = 1))
	size(yrep_groups)
end

# ╔═╡ 2404b839-3897-42c3-922b-eba1bca697d1
function ppc_bars!(ax, y, yrep, values)
	obs = [count(==(v), y) for v in values]
	reps = [count(==(v), r) for r in eachrow(yrep), v in values]
	barplot!(ax, values, obs; color = (:steelblue, 0.6), label = "y")
	rangebars!(ax, values, [quantile(c, 0.05) for c in eachcol(reps)], [quantile(c, 0.95) for c in eachcol(reps)];
		color = :black, whiskerwidth = 6)
	scatter!(ax, values, vec(median(reps; dims = 1)); color = :black, label = "y_rep")
end;

# ╔═╡ 5c100cf6-9189-4522-94f5-dcfba2ea6e82
let
	f = Figure(; size = (1000, 750))
	ax = Axis(f[1, 1]; title = "A: density overlay")
	for r in eachrow(yrep_lnorm[1:200:4000, :])
		k = kde(r); lines!(ax, k.x, k.density; color = (:lightblue, 0.8))
	end
	k = kde(y_lnorm); lines!(ax, k.x, k.density; color = :black, linewidth = 2)
	hideydecorations!(ax)
	ax = Axis(f[1, 2]; title = "B: T = sd", xlabel = "sd(y_rep)")
	hist!(ax, vec(std(yrep_bb; dims = 2)); bins = 30, color = (:lightblue, 0.8))
	vlines!(ax, [std(y_bb)]; color = :black, linewidth = 3)
	hideydecorations!(ax)
	ax = Axis(f[2, 1]; title = "C: bars", xticks = 0:6)
	ppc_bars!(ax, y_groups, yrep_groups, 0:6)
	g = f[2, 2] = GridLayout()
	for (j, (name, mask)) in enumerate([("High", high), ("Low", .!high)])
		ax = Axis(g[1, j]; title = "D: bars, group $name", xticks = 0:6)
		ppc_bars!(ax, y_groups[mask], yrep_groups[:, mask], 0:6)
	end
	f
end

# ╔═╡ 6010b7cf-39e7-49d1-981b-b265da73655b
md"
(A) The replicated data are symmetric while the data have a long right tail. (B) The data vary more than any replication. (C) The bars look fine. (D) Split by the group that the model leaves out, the High group sits above the replications at large counts and below at small ones.

The corresponding posterior predictive p-values for (B) and for the means of the two groups in (D):
"

# ╔═╡ bd1c5bd1-c4b5-400f-be9f-3b3130810c0a
(sd_check = mean(vec(std(yrep_bb; dims = 2)) .>= std(y_bb)),
 high_group_mean = mean(vec(mean(yrep_groups[:, high]; dims = 2)) .>= mean(y_groups[high])),
 low_group_mean = mean(vec(mean(yrep_groups[:, .!high]; dims = 2)) .>= mean(y_groups[.!high])))

# ╔═╡ ae676756-3ecd-4e3b-8401-a941be0f2cd1
md" ### Probability integral transform: the Kilpisjärvi temperatures (Figure 8.6)."

# ╔═╡ a7a5fa1b-b2c3-4ad5-9587-e423ddaa3d27
md"
A linear regression of the average summer temperature on year, with a student-t(3, 0, 0.03) prior on the slope as in the book's code. The book's code uses the series up to 2022; the book's repository has the series 1952-2013, used here.
"

# ╔═╡ df6f89c4-f7ca-4439-ab35-b4a3ed7cc478
begin
	kilpis = CSV.read(bw_datadir("kilpisjarvi", "kilpisjarvi-summer-temp.csv"), DataFrame; delim = ';')
	year, temp = kilpis.year, kilpis[:, "temp.summer"]
	n_k = length(temp)
end

# ╔═╡ c528d0c2-88b5-4431-93ef-215d32487a75
stan_kilpis = "
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real alpha;
  real beta;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(10, 10);
  beta ~ student_t(3, 0, 0.03);
  sigma ~ normal(0, 5);
  y ~ normal(alpha + beta * x, sigma);
}
generated quantities {
  array[N] real y_rep = normal_rng(alpha + beta * x, sigma);
  vector[N] log_lik;
  for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | alpha + beta * x[i], sigma);
}
";

# ╔═╡ 3c038bb3-117e-46b3-89a7-51e38e95da6b
begin
	fit_kilpis = stan(StanModel("kilpis", stan_kilpis), Sample(); seed = 48927,
		data = (N = n_k, x = year .- mean(year), y = temp))
	post_kilpis = posterior_df(fit_kilpis)
	yrep_k = Matrix(select(post_kilpis, r"^y_rep\."))
	ll_k = Matrix(select(post_kilpis, r"^log_lik\."))
	fit_summary(fit_kilpis, [:alpha, :beta, :sigma])[:, [:name, :Mean, :StdDev, Symbol("5%"), Symbol("95%"), :R_hat]]
end

# ╔═╡ d7e6f520-f84c-473c-b361-194603714005
md"
The PIT of observation ``i`` is the share of replications at most ``y_i``. If the predictive distributions are calibrated, the PIT values are close to uniform. The grey area is a simultaneous 95% band for the ECDF of uniform values (Säilynoja, Bürkner and Vehtari 2022); the book shows the POT-uniformity test (Tesso and Vehtari 2026) instead, which is not implemented here. The line is blue when it stays inside the band.
"

# ╔═╡ 0b417983-d985-4e6c-baea-f691c7a7b915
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

# ╔═╡ d51d368b-09a6-4af4-93e6-f58dda90b041
begin
	pit_post = [mean(yrep_k[:, i] .<= temp[i]) for i in 1:n_k]
	pit_loo = loo_pit(yrep_k, temp, ll_k)
end;

# ╔═╡ a88577fd-3dda-4a65-af70-ad0adaca1fbe
let
	f = Figure(; size = (1200, 400))
	ax = Axis(f[1, 1]; xlabel = "Year", ylabel = "Summer temperature (°C)", title = "50% and 90% predictive intervals")
	q(p) = [quantile(c, p) for c in eachcol(yrep_k)]
	rangebars!(ax, year, q(0.05), q(0.95); color = (:steelblue, 0.5))
	rangebars!(ax, year, q(0.25), q(0.75); color = :steelblue, linewidth = 4)
	scatter!(ax, year, temp; color = :black, markersize = 7)
	ax = Axis(f[1, 2]; xlabel = "PIT", ylabel = "ECDF", title = "PIT ECDF")
	pit_ecdf!(ax, pit_post)
	ax = Axis(f[1, 3]; xlabel = "PIT", ylabel = "ECDF difference", title = "PIT ECDF difference")
	pit_ecdf!(ax, pit_post; difference = true)
	f
end

# ╔═╡ bffaa4f2-530e-4d3e-84d4-f4926cbbc973
let
	q(p) = [quantile(c, p) for c in eachcol(yrep_k)]
	(inside_50 = mean(q(0.25) .<= temp .<= q(0.75)), inside_90 = mean(q(0.05) .<= temp .<= q(0.95)),
	 max_abs_difference_posterior_vs_loo_pit = maximum(abs.(pit_post .- pit_loo)))
end

# ╔═╡ 4b11372e-37cc-44cb-8ed2-0fc22644eec4
md"
With two parameters and 62 observations, the posterior PIT and the leave-one-out PIT (computed with Pareto-smoothed importance weights, `loo_pit`) are nearly the same:
"

# ╔═╡ 151aede1-91a0-48ef-a3ba-0d3525fd1ffb
let
	f = Figure(; size = (500, 400))
	ax = Axis(f[1, 1]; xlabel = "PIT", ylabel = "ECDF difference", title = "LOO-PIT ECDF difference")
	pit_ecdf!(ax, pit_loo; difference = true)
	f
end

# ╔═╡ 3abd0014-685e-449a-a70e-e4496ebed36f
md" ### Prior and posterior predictive checks in a hierarchical model."

# ╔═╡ 346568a8-0eaa-4a4c-9ae0-4eadac46dc9f
md"
The three kinds of replications in the text, for the 8 schools (Section 5.2), with priors normal(0, 20) on ``\mu`` and half-normal(0, 20) on ``\tau`` so that the prior predictive distribution exists: a new building (draw ``\mu, \tau`` from the prior, then new schools and data), a new urn in the same room (keep the posterior ``\mu, \tau``, draw new schools), and the same urn (keep the posterior ``\theta_j`` and draw new data).
"

# ╔═╡ ab87447a-7fed-473b-b071-6f19440332dd
stan_schools_rep = "
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[J] eta;
}
transformed parameters {
  vector[J] theta = mu + tau * eta;
}
model {
  mu ~ normal(0, 20);
  tau ~ normal(0, 20);
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
generated quantities {
  array[J] real y_same = normal_rng(theta, sigma);
  array[J] real y_new_schools;
  array[J] real y_prior;
  {
    real mu0 = normal_rng(0, 20);
    real tau0 = abs(normal_rng(0, 20));
    for (j in 1:J) {
      y_new_schools[j] = normal_rng(normal_rng(mu, tau), sigma[j]);
      y_prior[j] = normal_rng(normal_rng(mu0, tau0), sigma[j]);
    }
  }
}
";

# ╔═╡ 2d81952d-58e7-4e97-8242-43574715c09f
begin
	schools = CSV.read(bw_datadir("eight_schools", "eight_schools.csv"), DataFrame)
	post_schools = posterior_df(stan(StanModel("schools_rep", stan_schools_rep), Sample(; delta = 0.95); seed = 1,
		data = (J = 8, y = schools.y, sigma = schools.sigma)))
	reps = Dict(k => Matrix(select(post_schools, Regex("^$(k)\\."))) for k in ("y_prior", "y_new_schools", "y_same"))
end;

# ╔═╡ 0b30b191-a841-4f6d-a893-feaa0e81d95a
let
	f = Figure(; size = (1000, 380))
	ax = Axis(f[1, 1]; xlabel = "Replicated estimate for school A", title = "Three kinds of replication")
	for (k, label, color) in [("y_prior", "prior predictive (new building)", :grey),
			("y_new_schools", "new schools (same room)", :orange), ("y_same", "same schools (same urn)", :blue)]
		density!(ax, clamp.(reps[k][:, 1], -150, 150); color = (color, 0.3), strokecolor = color, strokewidth = 1, label = label)
	end
	vlines!(ax, [schools.y[1]]; color = :black, linewidth = 2)
	axislegend(ax; position = :lt)
	hideydecorations!(ax)
	ax = Axis(f[1, 2]; xlabel = "max of the 8 replicated estimates", title = "T(y) = max(y)")
	for (k, color) in [("y_prior", :grey), ("y_new_schools", :orange), ("y_same", :blue)]
		density!(ax, clamp.(vec(maximum(reps[k]; dims = 2)), -50, 200); color = (color, 0.3), strokecolor = color, strokewidth = 1)
	end
	vlines!(ax, [maximum(schools.y)]; color = :black, linewidth = 2)
	hideydecorations!(ax)
	f
end

# ╔═╡ a2357eb3-27e2-4b59-b228-ef588917734b
Dict(k => round(mean(vec(maximum(reps[k]; dims = 2)) .>= maximum(schools.y)); digits = 2) for k in keys(reps))

# ╔═╡ 80f788bd-2563-464b-ab1f-28ddda813af6
md"
None of the checks finds the largest estimate (28 in school A) surprising. The prior predictive distribution is much wider, as it allows any room in the building.
"

# ╔═╡ Cell order:
# ╠═c6390dff-6464-49b4-8fac-b9ba3181310b
# ╠═fb86a62d-abb6-48cf-ae60-3f0dfd7e85d7
# ╠═cf0f9a99-8da9-4993-9c70-6120c7341276
# ╟─bf442478-7637-4244-8c8c-b925e4560afc
# ╟─a26beaa6-b262-458c-8853-ba2e55245327
# ╠═1669339b-cd28-466e-b629-fb608e237447
# ╟─0ba9d61c-5ac2-45c3-9816-c5729f32fde4
# ╟─4226beec-3724-4374-919b-d740d0ac0247
# ╟─1f9ba0cc-569d-486f-b0ba-609f25956e7d
# ╠═48950e93-251b-44de-8309-d618c49728ec
# ╠═e28e2e33-8147-4aec-823d-0ea38c5de438
# ╠═d30f9098-5483-455e-992b-9e2e4e9f2dc3
# ╠═81a981da-171d-4e78-b981-13b1c1d62174
# ╠═2404b839-3897-42c3-922b-eba1bca697d1
# ╠═5c100cf6-9189-4522-94f5-dcfba2ea6e82
# ╟─6010b7cf-39e7-49d1-981b-b265da73655b
# ╠═bd1c5bd1-c4b5-400f-be9f-3b3130810c0a
# ╟─ae676756-3ecd-4e3b-8401-a941be0f2cd1
# ╟─a7a5fa1b-b2c3-4ad5-9587-e423ddaa3d27
# ╠═df6f89c4-f7ca-4439-ab35-b4a3ed7cc478
# ╠═c528d0c2-88b5-4431-93ef-215d32487a75
# ╠═3c038bb3-117e-46b3-89a7-51e38e95da6b
# ╟─d7e6f520-f84c-473c-b361-194603714005
# ╠═0b417983-d985-4e6c-baea-f691c7a7b915
# ╠═d51d368b-09a6-4af4-93e6-f58dda90b041
# ╠═a88577fd-3dda-4a65-af70-ad0adaca1fbe
# ╠═bffaa4f2-530e-4d3e-84d4-f4926cbbc973
# ╟─4b11372e-37cc-44cb-8ed2-0fc22644eec4
# ╠═151aede1-91a0-48ef-a3ba-0d3525fd1ffb
# ╟─3abd0014-685e-449a-a70e-e4496ebed36f
# ╟─346568a8-0eaa-4a4c-9ae0-4eadac46dc9f
# ╠═ab87447a-7fed-473b-b071-6f19440332dd
# ╠═2d81952d-58e7-4e97-8242-43574715c09f
# ╠═0b30b191-a841-4f6d-a893-feaa0e81d95a
# ╠═a2357eb3-27e2-4b59-b228-ef588917734b
# ╟─80f788bd-2563-464b-ab1f-28ddda813af6
