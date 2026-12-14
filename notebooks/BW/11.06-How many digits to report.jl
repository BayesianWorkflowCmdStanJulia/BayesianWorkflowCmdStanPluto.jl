### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ dc4e692b-dc9d-4c69-9b65-4ff02b5be8f6
using Pkg

# ╔═╡ 330212df-91b3-461b-a3a0-f28a0d1135db
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ e7ef4cfe-8501-4c4e-9bd8-95d1aa9cf730
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 8f8d1423-d175-4a93-a784-40da9cfabfef
md" ## Chapter 11.6 - Fitting statistical models: how many digits to report."

# ╔═╡ c7c060b5-a64f-4cc1-93e0-ec60ef9feecf
md" ##### Set page layout for notebook."

# ╔═╡ 8be4f24b-3f83-4479-9af0-664e87173437
notebook_layout()

# ╔═╡ 384f49da-e3da-410f-b10e-57f5c3fc6de1
md"""
Sections 11.5 and 11.6 of the book: effective sample size and Monte Carlo standard error for the slope of the Kilpisjärvi summer temperature model of Section 5.1, the variation over repeated runs, how many digits to report, and Figure 11.3.
"""

# ╔═╡ 4d8d30d4-a02b-4582-90bb-d84276802dd7
kilpis = CSV.read(bw_datadir("kilpisjarvi", "kilpisjarvi-summer-temp.csv"), DataFrame; delim = ';');

# ╔═╡ 32295923-4016-49b4-b5da-387b74dead1b
md"
The linear model of Section 5.1 (`digits/linear.stan` of the book), with the slope per century and the indicator of a positive slope as generated quantities:
"

# ╔═╡ 0e44a7e7-3371-4d96-8025-3293285330c9
stan_linear = "
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
  real pmualpha_c;
  real psalpha;
  real pmubeta;
  real psbeta;
  real pssigma;
}
transformed data {
  real xmean = mean(x);
  vector[N] x_c = x - xmean;
}
parameters {
  real alpha_c;
  real beta;
  real<lower=0> sigma;
}
model {
  alpha_c ~ normal(pmualpha_c, psalpha);
  beta ~ normal(pmubeta, psbeta);
  sigma ~ normal(0, pssigma);
  y ~ normal(alpha_c + beta*x_c, sigma);
}
generated quantities {
  real beta100 = beta * 100;
  int betapos = beta > 0;
}
";

# ╔═╡ 0ce98507-85d7-419c-8985-bf83e6d5f67c
begin
	m_linear = StanModel("kilpis_linear", stan_linear)
	kilpis_data = (N = nrow(kilpis), x = Float64.(kilpis.year), y = kilpis[:, "temp.summer"],
		pmualpha_c = 10.0, psalpha = 10.0, pmubeta = 0.0, psbeta = 0.1 / 3, pssigma = 1.0)
	fit = stan(m_linear, Sample(); data = kilpis_data, seed = 1)
	b100 = draws_matrix(fit, "beta100")
	s = draws_summary(b100)
	(mean = s.mean, q5 = s.q_lo, q95 = s.q_hi, rhat = s.rhat, ess_bulk = s.ess_bulk, ess_tail = s.ess_tail)
end

# ╔═╡ 73f2303f-e373-4bca-af48-3ac7bea0c8c0
md"
The book reports mean 1.97 and 90% interval (0.673, 3.24). Considering the width of the interval, 2.0 and (0.7, 3.2) are enough, or coarser: 1 to 3 degrees per century (about 80% probability) or 0 to 4 (about 99%):
"

# ╔═╡ b9c54385-edeb-4274-b54e-6fe10b351d31
let
	v = vec(b100)
	(pr_1_to_3 = mean(1 .< v .< 3), pr_0_to_4 = mean(0 .< v .< 4))
end

# ╔═╡ 78973185-0f85-47fd-b61f-d102f8c1a4b4
md" ### How many digits to report based on Monte Carlo standard error."

# ╔═╡ 236be1df-d9cd-4f8f-a4e0-749e2ede691b
md" Ten repetitions with different seeds:"

# ╔═╡ bc89a00a-a803-4c40-979e-fdbe6f2b338b
reps = DataFrame(map(1:10) do seed
	v = posterior_df(stan(m_linear, Sample(); data = kilpis_data, seed = 100 + seed)).beta100
	(seed = 100 + seed, mean = round(mean(v); digits = 2), q5 = round(quantile(v, 0.05); digits = 3), q95 = round(quantile(v, 0.95); digits = 2))
end)

# ╔═╡ 5768f0b2-0aef-48ef-b150-d45b23366c76
(mean_range = extrema(reps.mean), q5_range = extrema(reps.q5), q95_range = extrema(reps.q95))

# ╔═╡ 13bfb8ed-870b-4716-b935-e095a104a2c2
md"
Instead of repeating the computation, the MCSE estimates the same variation from one run (book: 0.0127, 0.0363, 0.0325; ESS 3816, 2525, 3153):
"

# ╔═╡ d0e199b4-250d-406c-830a-5377bf965201
(mcse_mean = mcse_mean(b100), mcse_q5 = mcse_quantile(b100, 0.05), mcse_q95 = mcse_quantile(b100, 0.95),
 ess_mean = ess_mean(b100), ess_q5 = ess_quantile(b100, 0.05), ess_q95 = ess_quantile(b100, 0.95),
 sd_of_10_repeated_means = std(reps.mean), sd_of_10_repeated_q5 = std(reps.q5))

# ╔═╡ 8a9aa910-ea45-4d3d-b773-53ba572798a0
md"
Twice the MCSE gives the likely Monte Carlo variation: about ±0.02 for the mean, ±0.07 for the quantiles, in line with the repetitions. The probability of a positive slope (book: 0.993 with MCSE 0.00146), and of a warming of more than 4 degrees per century, a rare event with a larger relative error:
"

# ╔═╡ 7f53f5a0-e634-4639-a651-96611aa9dcf4
let
	pos = Float64.(draws_matrix(fit, "betapos"))
	gt4 = Float64.(b100 .> 4)
	(pr_positive = mean(pos), mcse_positive = mcse_mean(pos), ess_positive = ess_mean(pos),
	 pr_above_4 = mean(gt4), mcse_above_4 = mcse_mean(gt4), ess_above_4 = ess_mean(gt4))
end

# ╔═╡ 2de7a759-6573-4586-92df-35907f3d8d29
md"
#### Rough estimates for how many iterations to run

With ``S`` independent draws and posterior sd 1, the MCSE of the mean is ``1/\sqrt{S}``, and the estimate varies by about ±3 MCSE (99.7%):
"

# ╔═╡ 8b190629-d81d-414f-a14d-a5f7c27c96cf
DataFrame([(draws = S, mcse = 1 / sqrt(S), variation_99_7 = 3 / sqrt(S)) for S in [10, 100, 2000, 10_000]])

# ╔═╡ 7e2e5869-992d-4ce6-8067-d5ba03a477b5
md" #### Figure 11.3: the posterior of the temperature increase, as a density estimate and as a quantile dot plot."

# ╔═╡ 2f96a24b-86d0-49b4-b7b9-dbda6ada177b
let
	v = vec(b100)
	q01, q10, q90, q99 = quantile(v, [0.005, 0.1, 0.9, 0.995])
	k = kde(v)
	f = Figure(; size = (1000, 360))
	ax1 = Axis(f[1, 1]; xlabel = "°C / 100 years")
	xs = range(q01, q99; length = 300)
	dens = pdf(k, xs)
	lines!(ax1, xs, dens; color = :black)
	x80 = range(q10, q90; length = 200)
	band!(ax1, x80, zero.(x80), pdf(k, x80); color = (:steelblue, 0.5))
	lines!(ax1, [mean(v), mean(v)], [0, pdf(k, mean(v))]; color = :blue, linewidth = 2)
	hideydecorations!(ax1); xlims!(ax1, -0.5, 4.5); ylims!(ax1, 0, nothing)
	# quantile dot plot: 100 quantiles, stacked in bins
	ax2 = Axis(f[1, 2]; xlabel = "°C / 100 years")
	qs = quantile(v, ((1:100) .- 0.5) ./ 100)
	w = 0.1
	bins = round.(qs ./ w) .* w
	ys = [count(==(bins[i]), bins[1:i]) for i in eachindex(bins)]
	scatter!(ax2, bins, ys .* 0.11 .+ 0.3; markersize = 9, color = :grey40)
	lines!(ax2, [q10, q90], [0.1, 0.1]; color = :black, linewidth = 4)
	lines!(ax2, [q01, q99], [0.1, 0.1]; color = :black, linewidth = 1)
	scatter!(ax2, [mean(v)], [0.1]; color = :black, markersize = 12)
	hideydecorations!(ax2); xlims!(ax2, -0.5, 4.5)
	f
end

# ╔═╡ Cell order:
# ╠═dc4e692b-dc9d-4c69-9b65-4ff02b5be8f6
# ╠═330212df-91b3-461b-a3a0-f28a0d1135db
# ╠═e7ef4cfe-8501-4c4e-9bd8-95d1aa9cf730
# ╟─8f8d1423-d175-4a93-a784-40da9cfabfef
# ╟─c7c060b5-a64f-4cc1-93e0-ec60ef9feecf
# ╠═8be4f24b-3f83-4479-9af0-664e87173437
# ╟─384f49da-e3da-410f-b10e-57f5c3fc6de1
# ╠═4d8d30d4-a02b-4582-90bb-d84276802dd7
# ╟─32295923-4016-49b4-b5da-387b74dead1b
# ╠═0e44a7e7-3371-4d96-8025-3293285330c9
# ╠═0ce98507-85d7-419c-8985-bf83e6d5f67c
# ╟─73f2303f-e373-4bca-af48-3ac7bea0c8c0
# ╠═b9c54385-edeb-4274-b54e-6fe10b351d31
# ╟─78973185-0f85-47fd-b61f-d102f8c1a4b4
# ╟─236be1df-d9cd-4f8f-a4e0-749e2ede691b
# ╠═bc89a00a-a803-4c40-979e-fdbe6f2b338b
# ╠═5768f0b2-0aef-48ef-b150-d45b23366c76
# ╟─13bfb8ed-870b-4716-b935-e095a104a2c2
# ╠═d0e199b4-250d-406c-830a-5377bf965201
# ╟─8a9aa910-ea45-4d3d-b773-53ba572798a0
# ╠═7f53f5a0-e634-4639-a651-96611aa9dcf4
# ╟─2de7a759-6573-4586-92df-35907f3d8d29
# ╠═8b190629-d81d-414f-a14d-a5f7c27c96cf
# ╟─7e2e5869-992d-4ce6-8067-d5ba03a477b5
# ╠═2f96a24b-86d0-49b4-b7b9-dbda6ada177b
