### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 521ea5be-10dc-4f08-93bd-b9dac0d067bf
using Pkg

# ╔═╡ 33466363-b02e-45c3-b009-5d1ecd97a264
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 0b5efc92-4e12-4d0f-b353-a8a185dc5a05
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 89db22b3-3b00-4086-ac5f-fea08b000f5f
md" ## Chapter 31.4 - Simulation-based calibration checking in model development workflow: putting it together."

# ╔═╡ dbb49de5-ffef-4b7f-adb4-c1dd00a93f1a
md" ##### Set page layout for notebook."

# ╔═╡ 6b946832-f1f2-4138-8768-609380534edc
notebook_layout()

# ╔═╡ 13124438-6035-4601-a071-6ddf1032ef54
md"""
The combined model: many datasets give fits with divergent transitions, which can be avoided by rejecting simulated datasets whose variance-to-mean ratio is small. The model then passes SBC with 500 simulations; the coverage and the simulated vs estimated values show what an experiment of this size can learn.
"""

# ╔═╡ c127afb5-6740-4922-97ae-a14ae40e6455
md" ### 31.4 Putting it together."

# ╔═╡ 04d68d8c-c084-47a0-b263-012520e9182a
stan_combined = "
data {
  int<lower=0> N_obs;
  array[N_obs] int y;
  int<lower=1> N_predictors;
  matrix[N_obs, N_predictors] X;
}
parameters {
  ordered[2] mu;
  vector[N_predictors] beta;
}
model {
  vector[N_obs] theta = inv_logit(X * beta);
  for(n in 1:N_obs) {
    target += log_mix(theta[n],
                      poisson_log_lpmf(y[n] | mu[1]),
                      poisson_log_lpmf(y[n] | mu[2]));
  }
  target += normal_lpdf(mu | 3, 1);
  target += normal_lpdf(beta[1] | 0, 2);
  target += normal_lpdf(beta[2:N_predictors] | 0, 1);
}
";

# ╔═╡ 9552a96c-fae6-4c23-b6de-c0904d957eef
# one simulated dataset of the combined model; also returns the Fano factor var(y) / mean(y)
function simulate_combined(rng; N_obs = 50, N_predictors = 3)
	mu = sort(3 .+ randn(rng, 2))
	beta = [2 * randn(rng); randn(rng, N_predictors - 1)]
	X = randn(rng, N_obs, N_predictors); X[:, 1] .= 1
	y = zeros(Int, N_obs)
	for n in 1:N_obs
		linpred = 0.0
		for p in 1:N_predictors
			linpred += X[n, p] * beta[p]
		end
		y[n] = rand(rng) < logistic(linpred) ? rand(rng, Poisson(exp(mu[1]))) : rand(rng, Poisson(exp(mu[2])))
	end
	truth = (; var"mu.1" = mu[1], var"mu.2" = mu[2], var"beta.1" = beta[1], var"beta.2" = beta[2], var"beta.3" = beta[3])
	(truth, (; N_obs, y, N_predictors, X), var(y) / mean(y))
end;

# ╔═╡ e42606a2-6f54-497f-ab2a-03900650608d
begin
	M = 100
	vars_combined = ["mu.1", "mu.2", "beta.1", "beta.2", "beta.3"]
	m_combined = StanModel("combined", stan_combined)
	fanos = Float64[]
	generate_combined(rng) = let (t, d, fano) = simulate_combined(rng); push!(fanos, fano); (t, d) end
	t_200 = @elapsed sbc_combined = sbc_run(m_combined, generate_combined, 200; vars = vars_combined, M, ntasks = 5, seed = 5749955)
	div_by_sim = combine(groupby(sbc_combined, :sim), :divergent => first => :divergent)
	(seconds = round(t_200), with_divergences = sum(div_by_sim.divergent .> 0), of = nrow(div_by_sim))
end

# ╔═╡ c89d5e30-a624-48e7-99dc-b96336f727d0
sbc_plot(sbc_combined; M, title = "combined model, 200 simulations")

# ╔═╡ 0d343001-4275-4b42-b72f-b4403e87784e
md"
Many fits have divergent transitions: besides the means being similar, extreme mixing probabilities can now put all observations in the same component.
"

# ╔═╡ e733ebe4-3170-49b4-bb1f-34010c882415
let
	fano = fanos[div_by_sim.sim]
	d = div_by_sim.divergent .> 0
	f = Figure(; size = (800, 450))
	for (i, (sel, l)) in enumerate([(d, "Has divergent transitions"), (.!d, "No divergent transitions")])
		ax = Axis(f[i, 1]; title = l, xlabel = i == 2 ? "Fano factor (log scale)" : "", xscale = log10)
		hist!(ax, fano[sel]; bins = exp10.(range(-0.2, 3.5; length = 40)), color = :grey)
		vlines!(ax, [1.8]; color = :blue)
	end
	f
end

# ╔═╡ 34661135-24f1-4cf7-9aa2-15ef2f58f271
md"
Figure 31.9: the ratio of variance to mean of the simulated datasets, for fits with and without divergent transitions. For Poisson data the ratio is 1; with similar components the data look Poisson. Datasets with a ratio below 1.8 can be rejected: this depends only on the data, so SBC remains valid (as long as the real data have a larger ratio).
"

# ╔═╡ 62313881-9acd-40f8-a9ce-4a99346d5ddf
function generate_combined_reject(rng)
	while true
		t, d, fano = simulate_combined(rng)
		fano >= 1.8 && return (t, d)
	end
end;

# ╔═╡ 2eb2158a-3ecb-4a5c-b013-a1166effe8e6
begin
	t_500 = @elapsed sbc_final = sbc_run(m_combined, generate_combined_reject, 500; vars = vars_combined, M, ntasks = 5, seed = 2)
	div_final = combine(groupby(sbc_final, :sim), :divergent => first => :divergent, :max_rhat => first => :max_rhat)
	(seconds = round(t_500), fits = nrow(div_final), with_divergences = sum(div_final.divergent .> 0), max_rhat_above_1_01 = sum(div_final.max_rhat .> 1.01))
end

# ╔═╡ cbbf0b69-7424-42ac-b204-eee97e3ec0b1
sbc_plot(sbc_final; M, title = "combined model with rejection, 500 simulations")

# ╔═╡ 3b02e342-6a7a-4571-832d-2c2e078390f1
# observed minus nominal coverage of central posterior intervals, with a 95% band from the Beta distribution
function coverage_plot(sbc; M = 100, ncols = 3)
	vars = unique(sbc.variable)
	f = Figure(; size = (330 * min(ncols, length(vars)), 280 * cld(length(vars), ncols)))
	w = range(0, 1; length = 101)
	for (i, v) in enumerate(vars)
		r = sbc.rank[sbc.variable .== v]; S = length(r)
		u = (r .+ 0.5) ./ (M + 1)                      # ranks as fractions in (0, 1)
		k = [count(abs.(u .- 0.5) .<= wi / 2) for wi in w]
		lo = [quantile(Beta(ki + 1, S - ki + 1), 0.025) for ki in k] .- w
		hi = [quantile(Beta(ki + 1, S - ki + 1), 0.975) for ki in k] .- w
		ax = Axis(f[cld(i, ncols), mod1(i, ncols)]; title = v, xlabel = "central interval width", ylabel = "Coverage diff")
		band!(ax, w, lo, hi; color = (:grey, 0.4))
		lines!(ax, w, k ./ S .- w; color = :black)
		hlines!(ax, [0]; color = :blue)
	end
	f
end;

# ╔═╡ 34488189-0de1-4232-8ea0-5ca38e5d1eb6
coverage_plot(sbc_final; M)

# ╔═╡ 52fad616-6730-4c1e-ab78-0ae8ef04899c
let d = sbc_final[sbc_final.variable .== "beta.1", :]
	u = (d.rank .+ 0.5) ./ (M + 1); k = count(abs.(u .- 0.5) .<= 0.475); S = nrow(d)
	(coverage_95_beta_1 = round(k / S; digits = 3), interval = round.(quantile.(Beta(k + 1, S - k + 1), [0.025, 0.975]); digits = 3))
end

# ╔═╡ 2ef83ffd-dab0-4f2d-a4c0-f8221a748cd4
md"
Figure 31.10: observed minus nominal coverage of central posterior intervals of all widths, with a 95% band. Book: the coverage of the 95% interval for beta[1] is consistent with an actual coverage between 93% and 97%.
"

# ╔═╡ 69d26620-a2d1-47ea-9b1b-082d723d3869
# simulated (true) values vs posterior means with approximate 90% intervals (mean ± 1.645 sd)
function sim_estimated(sbc; ncols = 3)
	vars = unique(sbc.variable)
	f = Figure(; size = (330 * min(ncols, length(vars)), 300 * cld(length(vars), ncols)))
	for (i, v) in enumerate(vars)
		d = sbc[sbc.variable .== v, :]
		ax = Axis(f[cld(i, ncols), mod1(i, ncols)]; title = v, xlabel = "Simulated value", ylabel = "Mean, 90% interval")
		rangebars!(ax, d.truth, d.mean .- 1.645 .* d.sd, d.mean .+ 1.645 .* d.sd; color = (:steelblue, 0.4))
		scatter!(ax, d.truth, d.mean; color = :black, markersize = 5)
		ablines!(ax, 0, 1; color = :red, linestyle = :dash)
	end
	f
end;

# ╔═╡ f2de06aa-326f-41e8-920f-08f031db3094
sim_estimated(sbc_final)

# ╔═╡ fa2ac2b0-8835-4f77-ab0a-2a25274966c1
let d = sbc_final[sbc_final.variable .== "beta.2", :]
	(Pr_90_interval_beta_2_excludes_0 = round(mean(abs.(d.mean) .> 1.645 .* d.sd); digits = 2),)
end

# ╔═╡ 8c92ab0e-1cd1-410b-8e67-19254d936c17
md"
Figure 31.11: the simulated values against the posterior means and approximate 90% intervals (mean ± 1.645 sd) after 500 simulations. The means mu are precisely estimated; the betas less so. The 90% interval for beta[2] excludes 0 in only about half of the simulations (book: around 50%), a reason to consider a larger sample size.
"

# ╔═╡ Cell order:
# ╠═521ea5be-10dc-4f08-93bd-b9dac0d067bf
# ╠═33466363-b02e-45c3-b009-5d1ecd97a264
# ╠═0b5efc92-4e12-4d0f-b353-a8a185dc5a05
# ╟─89db22b3-3b00-4086-ac5f-fea08b000f5f
# ╟─dbb49de5-ffef-4b7f-adb4-c1dd00a93f1a
# ╠═6b946832-f1f2-4138-8768-609380534edc
# ╟─13124438-6035-4601-a071-6ddf1032ef54
# ╟─c127afb5-6740-4922-97ae-a14ae40e6455
# ╠═04d68d8c-c084-47a0-b263-012520e9182a
# ╠═9552a96c-fae6-4c23-b6de-c0904d957eef
# ╠═e42606a2-6f54-497f-ab2a-03900650608d
# ╠═c89d5e30-a624-48e7-99dc-b96336f727d0
# ╟─0d343001-4275-4b42-b72f-b4403e87784e
# ╠═e733ebe4-3170-49b4-bb1f-34010c882415
# ╟─34661135-24f1-4cf7-9aa2-15ef2f58f271
# ╠═62313881-9acd-40f8-a9ce-4a99346d5ddf
# ╠═2eb2158a-3ecb-4a5c-b013-a1166effe8e6
# ╠═cbbf0b69-7424-42ac-b204-eee97e3ec0b1
# ╠═3b02e342-6a7a-4571-832d-2c2e078390f1
# ╠═34488189-0de1-4232-8ea0-5ca38e5d1eb6
# ╠═52fad616-6730-4c1e-ab78-0ae8ef04899c
# ╟─2ef83ffd-dab0-4f2d-a4c0-f8221a748cd4
# ╠═69d26620-a2d1-47ea-9b1b-082d723d3869
# ╠═f2de06aa-326f-41e8-920f-08f031db3094
# ╠═fa2ac2b0-8835-4f77-ab0a-2a25274966c1
# ╟─8c92ab0e-1cd1-410b-8e67-19254d936c17
