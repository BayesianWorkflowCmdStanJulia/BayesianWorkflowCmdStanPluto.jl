### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 5cb0888d-a66b-4d1b-b249-d73cc51b9e5e
using Pkg

# ╔═╡ ed37bc7a-9a1e-46d4-a729-f1c4f1c46d70
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 755e572d-69c2-4c97-a6c4-d64c2553f070
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 61c429a6-118e-481a-9b29-23d2a609e400
md" ## Chapter 10.5 - Statistical inference and scientific inference: simulated-data experimentation as virtual replication."

# ╔═╡ f18d9aee-49f8-4dab-9769-e071d09a198f
md" ##### Set page layout for notebook."

# ╔═╡ 996de6c3-28a5-428e-a651-5a168a59cd87
notebook_layout()

# ╔═╡ 461262fd-3190-400a-aabe-9417aa925880
md"""
Section 10.5 of the book, following `misc/chapter_10/section_10_05` (`hot_hand.R`, `sexratio.R` and its two Stan programs): simulations of the hot-hand estimator of Gilovich, Vallone and Tversky (1985) (Figures 10.3 and 10.4), and simulated replications of the beauty-and-sex-ratio study (Figures 10.5 and 10.6).
"""

# ╔═╡ 4b04f722-5a4b-4afe-a01d-8a6a6e2ad9c6
md" ### The hot hand in basketball."

# ╔═╡ b690ce1b-c469-4d2d-b288-7aaa995f1128
md"
26 players each take 100 shots. For each player the success rate after three straight hits and after three straight misses is computed, and these are averaged over the players who have both kinds of streaks, as in the original study.
"

# ╔═╡ 3c8ec496-20fc-4bd3-9412-2bfe33eafcb1
# Average success rate after k straight hits and after k straight misses, over the players
# who have at least one of each; p is a probability or a vector of probabilities, one per shot.
function expt(rng; n_players = 26, n_shots = 100, p = 0.5, k = 3)
	after_hits, after_misses = Float64[], Float64[]
	for _ in 1:n_players
		shots = rand(rng, n_shots) .< p
		before = [sum(view(shots, t - k:t - 1)) for t in k + 1:n_shots]
		after = shots[k + 1:n_shots]
		h, m = after[before .== k], after[before .== 0]
		if !isempty(h) && !isempty(m)
			push!(after_hits, mean(h)); push!(after_misses, mean(m))
		end
	end
	(mean(after_hits), mean(after_misses))
end;

# ╔═╡ 58c21138-c5aa-4b36-808a-62252c284203
begin
	t_shot = 1:100
	scenarios = [("coin flips, p = 0.5", 0.5, "46% and 54%"),
		("hot hand, 0.5 ± 0.2", 0.5 .+ 0.2 .* sin.(t_shot .* 2π ./ 100), "57% and 43%"),
		("hot hand, 0.5 ± 0.1", 0.5 .+ 0.1 .* sin.(t_shot .* 2π ./ 100), "49% and 51%"),
		("hot hand, 0.5 ± 0.115", 0.5 .+ 0.115 .* sin.(t_shot .* 2π ./ 100), "about equal")]
	hot3 = map(scenarios) do (label, p, book)
		rng = Xoshiro(10)
		r = [expt(rng; p) for _ in 1:1000]
		(scenario = label, after_3_hits = mean(first.(r)), after_3_misses = mean(last.(r)), book = book,
		 naive = first.(r) .- last.(r))
	end
	DataFrame([(; r.scenario, r.after_3_hits, r.after_3_misses, r.book) for r in hot3])
end

# ╔═╡ c0e26140-fa72-4b10-8e16-3b58205aa96d
md"
With independent shots at 50%, the expected rate after three hits is well below the rate after three misses: the estimator is biased. A real hot hand with success probability cycling between 38.5% and 61.5% gives an expected difference of zero.
"

# ╔═╡ 7f716a21-c35e-4550-82ed-58c873263f22
md" #### Figure 10.3: the naive estimate (rate after three hits minus rate after three misses) over 1000 simulations."

# ╔═╡ d93a7c8d-8898-4b2d-80c3-8988f0b56db5
let
	f = Figure(; size = (1000, 360))
	for (j, i) in enumerate([1, 4])
		ax = Axis(f[1, j]; title = j == 1 ? "Simulated from coin-flip model" : "Simulated from hot hand model",
			xlabel = "Naive estimate")
		hist!(ax, hot3[i].naive; bins = 40, color = (:steelblue, 0.7))
		vlines!(ax, [0.487 - 0.449]; color = :red, linewidth = 2)
		hideydecorations!(ax); xlims!(ax, -0.25, 0.25)
	end
	f
end

# ╔═╡ 06b9fd99-839e-4d73-9097-b1774f0011a9
md"
The red line is the difference in the original data, 48.7% - 44.9% (see below). Conditioning on just one previous shot:
"

# ╔═╡ 62cdddba-f194-4b92-8158-1eeed4ba4eca
hot1 = map(scenarios[[1, 4]]) do (label, p, book)
	rng = Xoshiro(11)
	r = [expt(rng; p, k = 1) for _ in 1:1000]
	(scenario = label, after_hit = mean(first.(r)), after_miss = mean(last.(r)), naive = first.(r) .- last.(r))
end;

# ╔═╡ d291f2d8-bc98-4e46-b26b-053ea184c58a
DataFrame([(; r.scenario, r.after_hit, r.after_miss, mean_naive = mean(r.naive), sd_naive = std(r.naive)) for r in hot1])

# ╔═╡ 38450811-d37b-49a2-a9e3-32655ed1094c
md" #### Figure 10.4: the naive estimate conditional on one previous shot."

# ╔═╡ 3ea436d8-a140-4c7b-9576-127e66819de7
let
	f = Figure(; size = (1000, 360))
	for (j, r) in enumerate(hot1)
		ax = Axis(f[1, j]; title = j == 1 ? "Simulated from coin-flip model" : "Simulated from hot hand model",
			xlabel = "Naive estimate")
		hist!(ax, r.naive; bins = 40, color = (:steelblue, 0.7))
		vlines!(ax, [0.487 - 0.467]; color = :red, linewidth = 2)
		hideydecorations!(ax); xlims!(ax, -0.08, 0.08)
	end
	f
end

# ╔═╡ 43920b7d-1a7e-4c87-91bd-778532272f39
md"
Less bias, but the two models give almost the same distribution: the data cannot tell them apart. With a simple two-state model, hot (60%) or cold (40%) half the time each, ``\Pr(\text{hit} | \text{hit}) = (0.5 \cdot 0.6^2 + 0.5 \cdot 0.4^2)/0.5 = 0.52``:
"

# ╔═╡ a7aaca02-f6ed-4748-b413-56430c2b377a
let
	p_hh = 0.5 * 0.6^2 + 0.5 * 0.4^2
	p_mh = 0.5 * 0.4 * 0.6 + 0.5 * 0.6 * 0.4
	(pr_hit_after_hit = p_hh / 0.5, pr_hit_after_miss = (0.5 - p_hh) / 0.5)
end

# ╔═╡ aeaeeaad-6974-4736-9690-97818ddf5ea8
md"
The original study's success rates after three misses, one miss, one hit and three hits were 44.9%, 46.7%, 48.7% and 48.7%. Where these differences fall in the simulated distributions:
"

# ╔═╡ d3775537-4321-41fe-b831-2d8f3374d2fa
(after_3_pr_coin_flip_at_least = mean(hot3[1].naive .>= 0.487 - 0.449), after_3_pr_hot_hand_at_least = mean(hot3[4].naive .>= 0.487 - 0.449),
 after_1_pr_coin_flip_at_least = mean(hot1[1].naive .>= 0.487 - 0.467), after_1_pr_hot_hand_at_least = mean(hot1[2].naive .>= 0.487 - 0.467))

# ╔═╡ 17c2a5cc-4543-4880-a333-75d84094c290
md"
The observed differences of 3.8 (three shots) and 2.0 (one shot) percentage points are very unlikely under the coin-flip model for three shots, and are typical under the hot-hand model: the data are much more consistent with a hot hand, as the book says.
"

# ╔═╡ 12a7f00e-7ace-419b-96bc-1a94378e7a61
md" ### Beauty and sex ratio."

# ╔═╡ 014f06c8-8a5c-4bf6-b8e6-ad2a00c93b5a
md"
The percentage of girl births for parents in five attractiveness categories (Figure 1.1). Least squares, and the Bayesian fit with informative priors ``a \sim \text{normal}(48.8, 0.5)``, ``b \sim \text{normal}(0, 0.2)``, with the book's two Stan programs. The book's `sexratio.R` passes ``\mu_a = 45.8``; the text uses 48.8, as here (and in the Chapter 1 notebook).
"

# ╔═╡ 22113ee4-935f-484b-bcf8-04576483c9d2
begin
	x_sr = collect(-2.0:2.0)
	y_sr = [50.0, 44, 50, 47, 56]
	ls = hcat(ones(5), x_sr) \ y_sr
end

# ╔═╡ 2e2fb84f-b788-4117-9aa3-2ed499335cec
stan_sexratio_linear_0 = "
data {
  int N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real a, b;
  real<lower=0> sigma;
}
model {
  y ~ normal(a + b*x, sigma);
}
";

# ╔═╡ 343f47f2-1a3b-490c-8a8a-a00bbe4e1ff2
stan_sexratio_linear_prior = "
data {
  int N;
  vector[N] x;
  vector[N] y;
  real mu_a, mu_b;
  real<lower=0> sigma_a, sigma_b;
}
parameters {
  real a, b;
  real<lower=0> sigma;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  y ~ normal(a + b*x, sigma);
}
";

# ╔═╡ 5d031602-f444-4c1f-80e5-e16e72d68ace
begin
	sr_data = (N = 5, x = x_sr, y = y_sr)
	opt_0 = stan(StanModel("sexratio_linear_0", stan_sexratio_linear_0), Optimize(); data = sr_data, seed = 123)
	post_1 = posterior_df(stan(StanModel("sexratio_linear_prior", stan_sexratio_linear_prior), Sample(); seed = 123,
		data = merge(sr_data, (mu_a = 48.8, sigma_a = 0.5, mu_b = 0.0, sigma_b = 0.2))))
	mle_0 = DataFrame(opt_0)
	(least_squares = (a = mle_0.a[1], b = mle_0.b[1]), bayes_median = (a = median(post_1.a), b = median(post_1.b)))
end

# ╔═╡ 928f359a-38b3-4b93-a5bd-a4530a1ee6a0
md" #### Figure 10.5."

# ╔═╡ 1123ed3f-d46d-40ba-9e1c-9dddd80477f7
let
	f = Figure(; size = (1000, 380))
	for (j, (title, a, b)) in enumerate([("Least-squares estimate", mle_0.a[1], mle_0.b[1]),
			("Bayes estimate with informative prior", median(post_1.a), median(post_1.b))])
		ax = Axis(f[1, j]; title, xlabel = "Attractiveness of parent", ylabel = "Percentage of girl babies",
			yticks = ([45, 50, 55], ["45%", "50%", "55%"]))
		scatter!(ax, x_sr, y_sr; color = :black)
		lines!(ax, [-2, 2], a .+ b .* [-2, 2]; color = :blue, linewidth = 2)
		text!(ax, 0.3, j == 1 ? 51.5 : 45; text = "y = $(round(a; digits = 1)) + $(round(b; digits = 1)) x", color = :blue)
		ylims!(ax, 43, 57)
	end
	f
end

# ╔═╡ 99d889fc-02fa-4ce4-a42d-0b10ba8b334f
md"
Simulated replications under the null model: 2792 births, girl probability 0.488 regardless of attractiveness, with 2%, 5%, 45%, 37% and 11% of the parents in the five categories.
"

# ╔═╡ f67b29bf-65ec-419a-9ecb-a0c795196927
begin
	n_cat = round.(Int, 2792 .* [0.02, 0.05, 0.45, 0.37, 0.11])
	rng_sr = Xoshiro(123)
	y_sim = [rand(rng_sr, Binomial(n, 0.488)) for _ in 1:1000, n in n_cat]
	pct_sim = 100 .* y_sim ./ n_cat'
	n_cat
end

# ╔═╡ 63cfca79-57d8-4a5a-9fe5-90a9cc1a42ce
md" #### Figure 10.6: 20 simulated replications with their least squares lines."

# ╔═╡ c97bb8a2-ade6-4d76-b8de-f9c296982f24
let
	f = Figure(; size = (1000, 700))
	for k in 1:20
		ax = Axis(f[(k - 1) ÷ 5 + 1, (k - 1) % 5 + 1]; yticks = ([45, 55], ["45%", "55%"]), xticks = -2:2,
			xlabel = k > 15 ? "Attractiveness of parent" : "", ylabel = k % 5 == 1 ? "% girls" : "")
		scatter!(ax, x_sr, pct_sim[k, :]; color = :black, markersize = 6)
		c = hcat(ones(5), x_sr) \ pct_sim[k, :]
		lines!(ax, [-2, 2], c[1] .+ c[2] .* [-2, 2]; color = :blue)
		ylims!(ax, 43, 57)
	end
	f
end

# ╔═╡ e03daf6f-1644-46d6-8d52-3cedf2e4e8bc
md"
Over all 1000 replications, the least squares slopes and the share of replications with a slope at least as large in absolute value as the observed 1.5, and the share in which the highest category differs from the rest at ``p < 0.05`` (the comparison reported in the original study):
"

# ╔═╡ 00d94c74-d21b-4236-a727-8bde9c5be3e4
let
	slopes = [(hcat(ones(5), x_sr) \ pct_sim[k, :])[2] for k in 1:1000]
	pvals = map(1:1000) do k
		p1, n1 = y_sim[k, 5] / n_cat[5], n_cat[5]
		p0, n0 = sum(y_sim[k, 1:4]) / sum(n_cat[1:4]), sum(n_cat[1:4])
		pp = (y_sim[k, 5] + sum(y_sim[k, 1:4])) / (n1 + n0)
		2 * ccdf(Normal(), abs(p1 - p0) / sqrt(pp * (1 - pp) * (1 / n1 + 1 / n0)))
	end
	(sd_slope = std(slopes), pr_abs_slope_at_least_1_5 = mean(abs.(slopes) .>= 1.5),
	 pr_top_vs_rest_significant = mean(pvals .< 0.05))
end

# ╔═╡ fd9bc08e-aba4-44d3-b4e5-8980ce928875
md"
Patterns as strong as the published one appear by chance in a sizable share of the null replications. A simulation like this, done before or after collecting the data, shows how noisy the study is even under ideal conditions.
"

# ╔═╡ Cell order:
# ╠═5cb0888d-a66b-4d1b-b249-d73cc51b9e5e
# ╠═ed37bc7a-9a1e-46d4-a729-f1c4f1c46d70
# ╠═755e572d-69c2-4c97-a6c4-d64c2553f070
# ╟─61c429a6-118e-481a-9b29-23d2a609e400
# ╟─f18d9aee-49f8-4dab-9769-e071d09a198f
# ╠═996de6c3-28a5-428e-a651-5a168a59cd87
# ╟─461262fd-3190-400a-aabe-9417aa925880
# ╟─4b04f722-5a4b-4afe-a01d-8a6a6e2ad9c6
# ╟─b690ce1b-c469-4d2d-b288-7aaa995f1128
# ╠═3c8ec496-20fc-4bd3-9412-2bfe33eafcb1
# ╠═58c21138-c5aa-4b36-808a-62252c284203
# ╟─c0e26140-fa72-4b10-8e16-3b58205aa96d
# ╟─7f716a21-c35e-4550-82ed-58c873263f22
# ╠═d93a7c8d-8898-4b2d-80c3-8988f0b56db5
# ╟─06b9fd99-839e-4d73-9097-b1774f0011a9
# ╠═62cdddba-f194-4b92-8158-1eeed4ba4eca
# ╠═d291f2d8-bc98-4e46-b26b-053ea184c58a
# ╟─38450811-d37b-49a2-a9e3-32655ed1094c
# ╠═3ea436d8-a140-4c7b-9576-127e66819de7
# ╟─43920b7d-1a7e-4c87-91bd-778532272f39
# ╠═a7aaca02-f6ed-4748-b413-56430c2b377a
# ╟─aeaeeaad-6974-4736-9690-97818ddf5ea8
# ╠═d3775537-4321-41fe-b831-2d8f3374d2fa
# ╟─17c2a5cc-4543-4880-a333-75d84094c290
# ╟─12a7f00e-7ace-419b-96bc-1a94378e7a61
# ╟─014f06c8-8a5c-4bf6-b8e6-ad2a00c93b5a
# ╠═22113ee4-935f-484b-bcf8-04576483c9d2
# ╠═2e2fb84f-b788-4117-9aa3-2ed499335cec
# ╠═343f47f2-1a3b-490c-8a8a-a00bbe4e1ff2
# ╠═5d031602-f444-4c1f-80e5-e16e72d68ace
# ╟─928f359a-38b3-4b93-a5bd-a4530a1ee6a0
# ╠═1123ed3f-d46d-40ba-9e1c-9dddd80477f7
# ╟─99d889fc-02fa-4ce4-a42d-0b10ba8b334f
# ╠═f67b29bf-65ec-419a-9ecb-a0c795196927
# ╟─63cfca79-57d8-4a5a-9fe5-90a9cc1a42ce
# ╠═c97bb8a2-ade6-4d76-b8de-f9c296982f24
# ╟─e03daf6f-1644-46d6-8d52-3cedf2e4e8bc
# ╠═00d94c74-d21b-4236-a727-8bde9c5be3e4
# ╟─fd9bc08e-aba4-44d3-b4e5-8980ce928875
