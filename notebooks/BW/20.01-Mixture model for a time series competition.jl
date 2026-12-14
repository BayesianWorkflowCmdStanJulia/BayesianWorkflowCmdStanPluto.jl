### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 083525b8-2795-46f4-8dcf-3f7297045656
using Pkg

# ╔═╡ 951f1581-c2f3-40e4-91c0-9affdd0fd271
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 8b96aba9-b950-4520-8d3f-9a1a5911921e
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 433240b2-2631-4740-9123-b2caf7d7d3a0
md" ## Chapter 20 - Using a fitted model for decision analysis: mixture model for a time series competition."

# ╔═╡ ce08e354-419b-495e-a7ca-78f1a90304c2
md" ##### Set page layout for notebook."

# ╔═╡ d91c008a-1fc5-4229-b74b-8306fab7c0c5
notebook_layout()

# ╔═╡ 3e82c5b2-e85c-4be9-be0f-aa94d32dfbfa
md"""
Chapter 20 of the book (`timeseries/timeseries.R`): a \$100,000 prize for classifying at least 900 of 1000 simulated time series as trendless or trending (up or down by 1°C per century), at \$10 per entry. A mixture model for the estimated slopes, and the decision whether to enter.
"""

# ╔═╡ 3f93033b-78ce-4f1f-82e2-4854cb64a31c
begin
	nums = parse.(Float64, split(read(bw_datadir("timeseries", "Series1000.txt"), String)))
	T, N = 135, 1000
	series = permutedims(reshape(nums, T, N))       # 1000 × 135, one series per row
	size(series)
end

# ╔═╡ 6ac0af22-d366-4990-b48a-955e57571482
md" ## Data exploration

#### Figure 20.1: the 1000 time series."

# ╔═╡ cd4995bf-0210-4166-a36d-fab379599ba8
let
	f = Figure(; size = (800, 450))
	ax = Axis(f[1, 1]; xlabel = "Time", ylabel = "y")
	for n in 1:N
		lines!(ax, 1:T, series[n, :]; color = (:black, 0.1), linewidth = 0.5)
	end
	f
end

# ╔═╡ 58611726-ed7c-4def-8142-0f20b7ad3ebd
md"
The lines fan out from a common starting point. Summarize each series by its least squares slope (per century: times 100). With autocorrelated series this is not the most efficient estimate, but the purpose here is the decision analysis.
"

# ╔═╡ 7e34c351-77e3-4ef4-8723-f72be680ac14
begin
	X = [ones(T) 1:T]
	XtXi = inv(X' * X)
	fits = map(1:N) do n
		β = X \ series[n, :]
		r = series[n, :] .- X * β
		(slope = 100 * β[2], se = 100 * sqrt(sum(abs2, r) / (T - 2) * XtXi[2, 2]))
	end
	slope, se = first.(fits), last.(fits)
	(mean_slope = mean(slope), sd_slope = std(slope), mean_se = mean(se))
end

# ╔═╡ 78869cc1-f5cb-48de-8a1a-9d8c0f7c8568
md" #### Figure 20.2: least squares slopes and their standard errors, and a histogram of the slopes."

# ╔═╡ 0b2b568f-3bb0-46f5-8125-010e22bc246a
let
	f = Figure(; size = (1000, 380))
	ax1 = Axis(f[1, 1]; xlabel = "Estimated slope", ylabel = "SE")
	scatter!(ax1, slope, se; color = :black, markersize = 3)
	ylims!(ax1, 0, 1.05 * maximum(se))
	ax2 = Axis(f[1, 2]; xlabel = "Estimated slope")
	hideydecorations!(ax2)
	hist!(ax2, slope; bins = (floor(10 * minimum(slope)):ceil(10 * maximum(slope))) ./ 10, color = :grey)
	f
end

# ╔═╡ 9a916e74-46a1-4918-a464-8da40a0bcdb4
md"
There is not much information in the standard errors. Given the description of the challenge, the histogram should be a mixture of distributions centered at 0, ``-1`` and 1.

## A mixture model

The slopes ``y_n`` come from a mixture of three normals with known means ``\mu = (0, -1, 1)``, a common unknown scale ``\sigma`` and unknown weights ``\theta``. The generated quantities give, for each series, the probability of each component.
"

# ╔═╡ 53b1c223-55eb-4a78-85c3-10d61fc4800b
stan_mixture_2 = "
data {
  int K;
  int N;
  array[N] real y;
  array[K] real mu;
}
parameters {
  simplex[K] theta;
  real<lower=0> sigma;
}
model {
  array[K] real ps;
  sigma ~ exponential(0.1);
  for (n in 1:N) {
    for (k in 1:K) {
      ps[k] = log(theta[k]) + normal_lpdf(y[n] | mu[k], sigma);
    }
    target += log_sum_exp(ps);
  }
}
generated quantities {
  matrix[N, K] p;
  for (n in 1:N) {
    vector[K] p_raw; 
    for (k in 1:K) {
      p_raw[k] = theta[k] * exp(normal_lpdf(y[n] | mu[k], sigma));
    }
    for (k in 1:K) {
      p[n, k] = p_raw[k] / sum(p_raw);
    }
  }
}
";

# ╔═╡ 0d38b52b-f5ed-49e4-99c4-b686f848862f
begin
	mix_data = (K = 3, N = N, y = slope, mu = [0.0, -1.0, 1.0])
	res_mix = stan(StanModel("mixture_2", stan_mixture_2), Sample(); data = mix_data, seed = 1123)
	post = posterior_df(res_mix)
	filter(r -> r.name in ("lp__", "theta[1]", "theta[2]", "theta[3]", "sigma"), fit_summary(res_mix))[:, [:name, :Mean, :StdDev, :R_hat, :ESS_bulk]]
end

# ╔═╡ c99551fc-f802-49d7-9cf2-bd75c4de6633
md"
The book: ``\theta = (0.54, 0.24, 0.22)``, ``\sigma = 0.40``. Convergence is fine. The weights are close to ``1/2, 1/4, 1/4``, probably the proportions of the simulation, and the standard deviation within each component is about 0.4. Components with different widths are not needed: the trends were described as added, and the histogram does not suggest different widths.

## Solving the decision problem

The probability of each component for each series, averaged over the posterior draws:
"

# ╔═╡ 3031843d-9be0-4f48-b32f-e81f43d71a49
begin
	prob = [mean(post[:, "p.$n.$k"]) for n in 1:N, k in 1:3]
	DataFrame(series = 1:10, zero_slope = round.(prob[1:10, 1]; digits = 2), negative = round.(prob[1:10, 2]; digits = 2), positive = round.(prob[1:10, 3]; digits = 2))
end

# ╔═╡ ffeda493-43b0-416a-83f6-475f77ce4ebd
md"
For each series we choose the component with the highest probability, which maximizes the expected number of correct classifications:
"

# ╔═╡ 11ef7b4e-fb8e-4b47-908c-6e98531bb07a
begin
	max_prob = vec(maximum(prob; dims = 2))
	choice = [argmax(prob[n, :]) for n in 1:N]
	(zero_slope = count(==(1), choice), negative = count(==(2), choice), positive = count(==(3), choice))
end

# ╔═╡ 0eefbe9e-e90c-451a-b186-96190c9c52bd
md"
The choices are not in proportion ``1/2, 1/4, 1/4``: there are more guesses of zero slope, the most common category, which is what maximizing the number of correct guesses calls for.

The number of correct guesses is a sum of independent (given the model) Bernoulli trials with probabilities `max_prob`:
"

# ╔═╡ 4d65ca5b-ee6a-465c-98b7-a34fddc57236
begin
	expected_correct = sum(max_prob)
	sd_correct = sqrt(sum(max_prob .* (1 .- max_prob)))
	p_win = cdf(Normal(expected_correct, sd_correct), 900 - 0.5) |> p -> 1 - p
	(expected_correct = round(expected_correct; digits = 1), sd_correct = round(sd_correct; digits = 1),
	 one_in = round(Int, 1 / ccdf(Normal(expected_correct, sd_correct), 900)),
	 one_in_with_continuity_correction = round(Int, 1 / p_win))
end

# ╔═╡ 4dcf7b26-6d94-4096-bec4-f019797e43b6
md"
The book: 854.0 expected correct guesses with a standard deviation of 10.3, and odds of winning of about 1 in 200,000. The normal approximation is crude this far in the tail; the exact distribution of the sum of independent Bernoulli variables (the Poisson binomial distribution) gives:
"

# ╔═╡ 5dc84768-89bc-47af-8f6f-874b72cffe3c
let
	# distribution of the number of correct guesses by dynamic programming
	d = [1.0]
	for p in max_prob
		d = [d .* (1 - p); 0.0] .+ [0.0; d .* p]
	end
	p900 = sum(d[901:end])                         # d[k + 1] = P(k correct)
	(p_at_least_900 = p900, one_in = round(Int, 1 / p900))
end

# ╔═╡ 8048400b-3b05-4f43-9b2e-e994166c5ff7
md"
About 1 in 380,000: the normal approximation (1 in 200,000) even overstates the chance. For the bet to be worth its \$10 entry fee, even by expected monetary value, the probability of winning would have to be at least 1 in 10,000. It is far smaller, even assuming the challenge was run exactly as described. There is one caveat: the series are highly autocorrelated, so least squares may not be the most efficient way to estimate the slopes; a better estimate could give more discrimination between the components.

## General lessons

The fitted model is not the end of the analysis: here it gives, for each series, probabilities that feed a decision (which category to guess), and the expected outcome and its uncertainty feed the decision whether to play at all. A probabilistic model made it possible to compute the chance of reaching the 900 threshold, which point classifications alone would not give.
"

# ╔═╡ Cell order:
# ╠═083525b8-2795-46f4-8dcf-3f7297045656
# ╠═951f1581-c2f3-40e4-91c0-9affdd0fd271
# ╠═8b96aba9-b950-4520-8d3f-9a1a5911921e
# ╟─433240b2-2631-4740-9123-b2caf7d7d3a0
# ╟─ce08e354-419b-495e-a7ca-78f1a90304c2
# ╠═d91c008a-1fc5-4229-b74b-8306fab7c0c5
# ╟─3e82c5b2-e85c-4be9-be0f-aa94d32dfbfa
# ╠═3f93033b-78ce-4f1f-82e2-4854cb64a31c
# ╟─6ac0af22-d366-4990-b48a-955e57571482
# ╠═cd4995bf-0210-4166-a36d-fab379599ba8
# ╟─58611726-ed7c-4def-8142-0f20b7ad3ebd
# ╠═7e34c351-77e3-4ef4-8723-f72be680ac14
# ╟─78869cc1-f5cb-48de-8a1a-9d8c0f7c8568
# ╠═0b2b568f-3bb0-46f5-8125-010e22bc246a
# ╟─9a916e74-46a1-4918-a464-8da40a0bcdb4
# ╠═53b1c223-55eb-4a78-85c3-10d61fc4800b
# ╠═0d38b52b-f5ed-49e4-99c4-b686f848862f
# ╟─c99551fc-f802-49d7-9cf2-bd75c4de6633
# ╠═3031843d-9be0-4f48-b32f-e81f43d71a49
# ╟─ffeda493-43b0-416a-83f6-475f77ce4ebd
# ╠═11ef7b4e-fb8e-4b47-908c-6e98531bb07a
# ╟─0eefbe9e-e90c-451a-b186-96190c9c52bd
# ╠═4d65ca5b-ee6a-465c-98b7-a34fddc57236
# ╟─4dcf7b26-6d94-4096-bec4-f019797e43b6
# ╠═5dc84768-89bc-47af-8f6f-874b72cffe3c
# ╟─8048400b-3b05-4f43-9b2e-e994166c5ff7
